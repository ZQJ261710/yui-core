"""Layer-1 cloud web search and SSRF-guarded webpage fetch plugin."""

from __future__ import annotations

import html
import ipaddress
import re
import socket
from collections.abc import Callable
from html.parser import HTMLParser
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from kernel.config import KernelConfig
from kernel.schemas import RiskLevel
from kernel.tools.base import BaseTool, ToolContext
from kernel.tools.registry import ToolRegistry

_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}
_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "0.0.0.0", "::1"}
_BLOCKED_SUFFIXES = (".local", ".internal", ".localhost", ".arpa")


def _strip_tags(raw_html: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw_html)
    return " ".join(html.unescape(text).split())


def _parse_bing_html(html_text: str, max_results: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for block in re.findall(
        r'<li[^>]*class="[^"]*\bb_algo\b[^"]*"[^>]*>([\s\S]*?)</li>',
        html_text,
        flags=re.IGNORECASE,
    ):
        link = re.search(
            r"<h2[^>]*>[\s\S]*?<a[^>]*href=[\"']([^\"']+)[\"'][^>]*>([\s\S]*?)</a>",
            block,
            flags=re.IGNORECASE,
        )
        if not link:
            continue
        url = html.unescape(link.group(1))
        title = _strip_tags(link.group(2))
        if not url.startswith(("http://", "https://")) or not title:
            continue
        snip_m = re.search(
            r'<div[^>]*class="[^"]*b_caption[^"]*"[^>]*>[\s\S]*?<p[^>]*>([\s\S]*?)</p>',
            block,
            flags=re.IGNORECASE,
        )
        snippet = _strip_tags(snip_m.group(1))[:280] if snip_m else ""
        results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


def _parse_ddg_html(html_text: str, max_results: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    links = re.findall(
        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)</a>',
        html_text,
        flags=re.IGNORECASE,
    )
    snippets = re.findall(
        r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)</a>'
        r'|<div[^>]*class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)</div>',
        html_text,
        flags=re.IGNORECASE,
    )
    for idx, (href, raw_title) in enumerate(links):
        url = html.unescape(href)
        if "duckduckgo.com/l/?" in url:
            qs = parse_qs(urlparse(url).query)
            if qs.get("uddg"):
                url = unquote(qs["uddg"][0])
        title = _strip_tags(raw_title)
        if not url.startswith(("http://", "https://")) or not title:
            continue
        snip_raw = ""
        if idx < len(snippets):
            snip_raw = snippets[idx][0] or snippets[idx][1] or ""
        results.append({"title": title, "url": url, "snippet": _strip_tags(snip_raw)[:280]})
        if len(results) >= max_results:
            break
    return results


class _ReadableHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"}:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript", "svg"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        self.text_parts.append(data)


def _html_to_text(raw_html: str) -> tuple[str, str]:
    parser = _ReadableHTMLParser()
    parser.feed(raw_html)
    title = " ".join("".join(parser.title_parts).split()).strip()
    body = "".join(parser.text_parts)
    lines = [" ".join(line.split()) for line in body.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return title, cleaned


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return (
        ip_obj.is_loopback
        or ip_obj.is_private
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    )


def validate_public_http_url(url: str) -> str:
    """Validate URL scheme and reject localhost/private/link-local SSRF targets."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        raise ValueError("只允许读取 http:// 或 https:// 公网网址")

    host = parsed.hostname.strip().rstrip(".").casefold()
    if host in _BLOCKED_HOSTNAMES or host.endswith(_BLOCKED_SUFFIXES):
        raise ValueError(f"禁止访问内网或本机地址：{host}")

    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if _is_forbidden_ip(ip_obj):
            raise ValueError(f"禁止访问保留或私有 IP：{host}")
        return parsed.geturl()

    # Best-effort DNS resolution guard (ignore offline DNS failure so mocked transports work)
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
        for info in infos:
            addr = info[4][0].split("%", 1)[0]
            resolved = ipaddress.ip_address(addr)
            if _is_forbidden_ip(resolved):
                raise ValueError(f"目标域名解析到非公网地址：{addr}")
    except OSError:
        pass
    return parsed.geturl()


class WebSearchTool(BaseTool):
    name = "web_search"
    group = "web"
    risk = RiskLevel.SAFE
    timeout_sec = 12.0
    description = "联网搜索实时信息（天气、新闻、音乐、资料等）。通常搜 1 次拿摘要即可。"
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "搜索关键词，建议简洁具体"},
            "max_results": {"type": "integer", "description": "最多返回条数（1~10），默认 5"},
        },
        "required": ["query"],
    }

    def __init__(
        self, *, client_factory: Optional[Callable[[], httpx.AsyncClient]] = None
    ) -> None:
        self._client_factory = client_factory

    def summarize(self, args: dict[str, Any]) -> str:
        return f"联网搜索：{str(args.get('query') or '').strip()}"

    def _new_client(self) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory()
        return httpx.AsyncClient(timeout=8.0, follow_redirects=True, headers=_HTTP_HEADERS)

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            return {"ok": False, "error": "query 不能为空"}
        max_results = min(10, max(1, int(args.get("max_results") or 5)))

        results: list[dict[str, str]] = []
        engine = "bing"
        errors: list[str] = []

        async with self._new_client() as client:
            try:
                resp = await client.get(
                    "https://cn.bing.com/search",
                    params={"q": query, "count": str(max_results + 2)},
                )
                resp.raise_for_status()
                results = _parse_bing_html(resp.text, max_results)
            except Exception as exc:
                errors.append(f"bing: {exc}")

            if not results:
                engine = "duckduckgo"
                try:
                    resp = await client.get(
                        "https://html.duckduckgo.com/html/",
                        params={"q": query},
                    )
                    resp.raise_for_status()
                    results = _parse_ddg_html(resp.text, max_results)
                except Exception as exc:
                    errors.append(f"ddg: {exc}")

        if not results and errors:
            return {"ok": False, "error": f"联网搜索请求失败：{' | '.join(errors)}"}

        return {
            "ok": True,
            "query": query,
            "engine": engine,
            "count": len(results),
            "results": results,
        }


class WebFetchTool(BaseTool):
    name = "web_fetch"
    group = "web"
    risk = RiskLevel.SAFE
    timeout_sec = 12.0
    description = "读取指定公网网页的正文摘要。"
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "要读取的 http:// 或 https:// 网址"},
            "max_chars": {"type": "integer", "description": "最多返回字符数（500~6000），默认 2800"},
        },
        "required": ["url"],
    }

    def __init__(
        self, *, client_factory: Optional[Callable[[], httpx.AsyncClient]] = None
    ) -> None:
        self._client_factory = client_factory

    def summarize(self, args: dict[str, Any]) -> str:
        return f"读取网页：{str(args.get('url') or '').strip()}"

    def _new_client(self) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory()
        return httpx.AsyncClient(timeout=10.0, follow_redirects=True, headers=_HTTP_HEADERS)

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        safe_url = validate_public_http_url(str(args.get("url") or ""))
        max_chars = min(6000, max(500, int(args.get("max_chars") or 2800)))

        title = ""
        content = ""
        final_url = safe_url
        source = "direct"
        direct_err: Optional[Exception] = None

        async with self._new_client() as client:
            try:
                resp = await client.get(safe_url)
                resp.raise_for_status()
                final_url = str(resp.url)
                validate_public_http_url(final_url)
                ctype = (resp.headers.get("content-type") or "").lower()
                if "html" in ctype or "<html" in resp.text[:400].lower():
                    title, content = _html_to_text(resp.text)
                else:
                    content = resp.text.strip()
            except ValueError:
                raise
            except Exception as exc:
                direct_err = exc

            if not content or len(content) < 120:
                try:
                    jina_resp = await client.get(
                        f"https://r.jina.ai/{safe_url}",
                        headers={**_HTTP_HEADERS, "Accept": "text/plain"},
                    )
                    jina_resp.raise_for_status()
                    jina_text = jina_resp.text.strip()
                    if len(jina_text) > len(content):
                        content = jina_text
                        source = "jina_reader"
                except Exception as jina_exc:
                    if direct_err is not None and not content:
                        return {
                            "ok": False,
                            "error": f"读取网页失败：{direct_err}（备用读取也失败：{jina_exc}）",
                        }

        if not content:
            return {"ok": False, "error": "网页返回内容为空，未能提取到可读正文"}

        return {
            "ok": True,
            "url": final_url,
            "title": title,
            "source": source,
            "length": len(content),
            "truncated": len(content) > max_chars,
            "content": content[:max_chars],
        }


def register(registry: ToolRegistry, _config: KernelConfig) -> None:
    registry.register(WebSearchTool())
    registry.register(WebFetchTool())
