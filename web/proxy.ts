import { NextRequest, NextResponse } from "next/server";
import { parseAuthEnabled } from "./lib/api";
import { resolveBackendApiBase } from "./lib/backend-runtime-config";
import { prepareBackendForwardHeaders } from "./lib/backend-forward";
import {
  CODEX_CALLBACK_API_PATH,
  COOKIE_NAME,
  LOGIN_PATH,
  classifyToken,
  isAuthExempt,
  isBackendPath,
  isCodexCallbackPath,
  isRetiredPagePath,
  isWebSocketPath,
} from "./lib/proxy-policy";

// Backend base URL for `/api/*` and `/ws/*` rewrites. The container entrypoint
// exports `DEEPTUTOR_API_BASE_URL` from `data/user/settings/system.json`
// (preferring `next_public_api_base`, then `next_public_api_base_external`,
// then `http://127.0.0.1:${BACKEND_PORT}`). This last-resort default applies
// only when nothing exported the variable at all.
//
// The loopback is spelled as the IPv4 literal, not `localhost`: on a dual-stack
// host that name resolves to ::1 first, while uvicorn binds 0.0.0.0 (IPv4
// only), so every rewrite would fail to connect.
const API_BASE_URL = resolveBackendApiBase();

const AUTH_ENABLED = parseAuthEnabled(
  process.env.DEEPTUTOR_AUTH_ENABLED ?? process.env.NEXT_PUBLIC_AUTH_ENABLED,
);

// Redirect to the login page, preserving the intended destination in `next`.
// A present-but-invalid cookie is cleared so the browser stops resending it;
// when no cookie was sent there is nothing to clear.
function redirectToLogin(
  req: NextRequest,
  { clearCookie }: { clearCookie: boolean },
): NextResponse {
  const loginUrl = req.nextUrl.clone();
  loginUrl.pathname = LOGIN_PATH;
  loginUrl.search = "";
  loginUrl.searchParams.set(
    "next",
    `${req.nextUrl.pathname}${req.nextUrl.search}`,
  );
  const response = NextResponse.redirect(loginUrl);
  if (clearCookie) response.cookies.delete(COOKIE_NAME);
  return response;
}

const BUILD_ID = process.env.NEXT_PUBLIC_BUILD_ID || "unknown";
const BUILD_COOKIE = "dt_build";

/**
 * [local patch: P-034] 客户端拿着旧版本的缓存时，让它把该源的 HTTP 缓存整块丢掉。
 *
 * 为什么需要：`no-store`（P-033）只能约束"以后"的缓存条目。部署前就已经躺在浏览器
 * 缓存里的旧 HTML 仍然"新鲜"，浏览器可以完全不发请求就整页复用，旧 chunk 也已缓存在
 * 本地——这时无论按 F5、还是在地址栏重新输入地址，都可能真的不联网（2026-11-28 实测：
 * 页面一直在发 RSC 请求，但文档请求为 0，服务器上旧 chunk 已是 404，页面却照常运行）。
 *
 * 做法：文档、RSC、`/api` 透传响应统一带上构建号 cookie；发现客户端手里的构建号
 * 与当前不同，就回 `Clear-Site-Data: "cache"`（浏览器会丢弃该源的缓存，含旧 HTML
 * 与旧 chunk），并立即写入新构建号，避免反复清理。这样不需要用户清缓存、不需要换
 * URL，下一次刷新必然是全新资源。
 */
function stampBuild(req: NextRequest, res: NextResponse): NextResponse {
  const seen = req.cookies.get(BUILD_COOKIE)?.value;
  if (seen !== BUILD_ID) {
    res.headers.set("Clear-Site-Data", '"cache"');
    res.cookies.set(BUILD_COOKIE, BUILD_ID, {
      path: "/",
      sameSite: "lax",
      maxAge: 60 * 60 * 24 * 365,
    });
  }
  return res;
}

/**
 * [local patch: P-033] HTML 文档响应禁止缓存。
 *
 * 背景（2026-11-27 实测）：Next 给预渲染页面打的响应头是
 *   Cache-Control: s-maxage=31536000
 *   x-nextjs-prerender: 1,1
 * 部署新版本后，浏览器手里那份旧 HTML 仍然"新鲜"，它引用的旧 chunk 又在自己的
 * 磁盘缓存里，于是整页可以完全不用服务器就跑起来——普通 F5、甚至在地址栏重新
 * 输入地址都可能命中缓存。表现为"新版本部署了，页面还是旧的"。
 *
 * 只对文档请求（Accept 含 text/html）加 no-store：静态资源是内容哈希命名，
 * 仍然走原来的长期缓存，刷新性能与首屏速度不受影响。验收：
 *   (Invoke-WebRequest 'http://<frontend-host>:<port>/' -UseBasicParsing).Headers['Cache-Control']
 * 期望 `no-store, must-revalidate`，不再是 s-maxage=31536000。
 */
function documentResponse(req: NextRequest): NextResponse {
  const response = NextResponse.next();
  const accept = req.headers.get("accept") ?? "";
  if (accept.includes("text/html")) {
    response.headers.set("Cache-Control", "no-store, must-revalidate");
    response.headers.set("Pragma", "no-cache");
    response.headers.set("Expires", "0");
  }
  return stampBuild(req, response);
}

export function proxy(req: NextRequest): NextResponse {
  const { pathname, search } = req.nextUrl;

  if (isCodexCallbackPath(pathname)) {
    return NextResponse.rewrite(
      new URL(CODEX_CALLBACK_API_PATH + search, API_BASE_URL),
    );
  }

  if (isRetiredPagePath(pathname)) {
    return new NextResponse(null, { status: 404 });
  }

  // 1. Bridge the origin gap: forward backend-relative paths to the API server.
  //    This keeps the URL knowledge in one place (the entrypoint + system.json)
  //    rather than baked into the frontend bundle.
  if (isBackendPath(pathname)) {
    // [local patch: P-034] 透传响应也带构建号：旧页面即便只在发数据请求，
    // 也能被这条头触发一次缓存清理。
    return stampBuild(
      req,
      NextResponse.rewrite(new URL(pathname + search, API_BASE_URL), {
        request: {
          headers: prepareBackendForwardHeaders(req.headers, {
            allowWebSocketUpgrade:
              req.method === "GET" && isWebSocketPath(pathname),
          }),
        },
      }),
    );
  }

  // 2. Auth gate — multi-user mode only. Disabled by default, and never blocks
  //    auth pages, Next.js internals, or public static assets (see
  //    isAuthExempt: that exemption is what keeps the logo/banner images
  //    loading once login is enabled — issue #599).
  if (!AUTH_ENABLED || isAuthExempt(pathname)) {
    return documentResponse(req);
  }

  const token = req.cookies.get(COOKIE_NAME)?.value;
  if (classifyToken(token, Date.now()) !== "valid") {
    return redirectToLogin(req, { clearCookie: Boolean(token) });
  }

  return documentResponse(req);
}

export const config = {
  // Run on every request except Next.js internals and the favicon. The /api/*
  // and /ws/* paths are explicitly handled above (rewritten to the backend);
  // Knowledge-base creation and upload requests that carry multipart bodies
  // are handled by dedicated App Router endpoints that stream directly to
  // FastAPI. The browser's list call uses /api/knowledge-bases/list so it can
  // pass through the normal backend rewrite below. Excluding multipart routes
  // here is crucial:
  // merely entering Proxy makes Next clone and cap the multipart body.
  // the browser's /_next/image optimizer requests are excluded here, while the
  // optimizer's loopback fetch for the source image (e.g. /logo.png) is let
  // through the auth gate by isAuthExempt.
  matcher: [
    "/((?!_next/static|_next/image|favicon.ico|api/knowledge-bases(?:$|/[^/]+/upload(?:/|$))).*)",
  ],
};
