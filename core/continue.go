package core

import (
	"errors"
	"fmt"
)

// ErrCannotContinue is returned by Run, RunStream and Iter when WithContinue
// is given and the run cannot go on from its history as it is: the history is
// empty or does not end with a ModelRequest that has parts, or a prompt or
// initial request parts were given.
var ErrCannotContinue = errors.New("core: cannot continue the run")

// WithContinue makes the run go on from the history given with WithMessages
// or WithSnapshot exactly as it is. No request is added: no system prompt, no
// dynamic system prompt, no knowledge-base context and no user prompt. The
// first model request sends that history, through the agent's history
// processors as every request does.
//
// Use it to resume a run whose last recorded message is a request, for
// example the tool results of a turn whose next model call was cut off. The
// history must end with a ModelRequest that has parts, every tool call in it
// must already have its result, and the prompt must be empty with no
// WithInitialRequestParts; otherwise the run returns ErrCannotContinue
// before OnRunStart fires. The tool-call pairing is not checked.
//
// The model, tools, hooks and system prompts come from the agent as for any
// run, and deps, settings and limits from the run options. Usage, limits and
// turn numbers count from zero unless WithSnapshot restores them. Given with
// WithDeferredResults and a non-empty history, the deferred results are
// merged as they are without this option, and WithContinue changes nothing.
func WithContinue() RunOption {
	return func(c *runConfig) {
		c.continueRun = true
	}
}

// checkContinue reports whether a run can go on from messages as they are.
func checkContinue(messages []ModelMessage, prompt string, initialRequestParts []ModelRequestPart) error {
	if prompt != "" || len(initialRequestParts) > 0 {
		return fmt.Errorf("%w: a continued run takes no prompt and no initial request parts", ErrCannotContinue)
	}
	if len(messages) == 0 {
		return fmt.Errorf("%w: the history is empty", ErrCannotContinue)
	}
	if last, ok := messages[len(messages)-1].(ModelRequest); !ok || len(last.Parts) == 0 {
		return fmt.Errorf("%w: the history does not end with a model request that has parts", ErrCannotContinue)
	}
	return nil
}
