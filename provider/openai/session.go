package openai

import (
	"context"
	"net/http"
)

// sessionIDKey is the context key of the session id.
type sessionIDKey struct{}

// ContextWithSessionID returns a copy of ctx with which every HTTP request
// the provider sends carries id as its session id, in the X-Session-Id
// header. OpenRouter groups requests by it and uses it as a sticky routing
// key. An empty id sends no header, and a provider with ChatGPT auth never
// sends it, whatever ctx carries.
func ContextWithSessionID(ctx context.Context, id string) context.Context {
	return context.WithValue(ctx, sessionIDKey{}, id)
}

// sessionIDFromContext returns the session id ctx carries, or "" if none.
func sessionIDFromContext(ctx context.Context) string {
	id, _ := ctx.Value(sessionIDKey{}).(string)
	return id
}

// setSessionHeader sets the X-Session-Id header from req's context, unless
// the id is empty or the provider has ChatGPT auth.
func (p *Provider) setSessionHeader(req *http.Request) {
	if p.hasChatGPTAuth() {
		return
	}
	if id := sessionIDFromContext(req.Context()); id != "" {
		req.Header.Set("X-Session-Id", id)
	}
}
