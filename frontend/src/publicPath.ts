const PREFIX = "/qoc";

/** `/qoc` on the public site. Empty when opened directly on the app port. */
export function publicBase(): string {
  const path = window.location.pathname;
  if (path === PREFIX || path.startsWith(`${PREFIX}/`)) return PREFIX;
  return "";
}

/** Browser path for an app route, API call, or file. */
export function withBase(path: string): string {
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return `${publicBase()}${normalized}`;
}

export function apiFetch(path: string, init?: RequestInit): Promise<Response> {
  return fetch(withBase(path), init);
}

/** App route with the public `/qoc` prefix removed. */
export function appPathname(path: string): string {
  if (path === PREFIX) return "/";
  if (path.startsWith(`${PREFIX}/`)) return path.slice(PREFIX.length) || "/";
  return path;
}
