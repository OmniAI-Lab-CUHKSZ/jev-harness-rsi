"""Use the official Jev review on low-confidence decisions."""


def review_settings(settings):
    if settings.get("step_review_threshold") is None:
        return {}
    return {
        "step_review_threshold": settings["step_review_threshold"],
        "step_review_thinking_budget": settings["step_review_thinking_budget"],
    }


class AdaptiveChoice:
    def _model(self, operation, **request):
        threshold = self.step_review_threshold
        if (operation == "decide" and request.get("thinking") == "off" and threshold is not None
                and self.requests + 1 < self.max_calls):
            # The official endpoint scores the choices once and reviews only below the threshold.
            request.update({
                "thinking": "auto", "threshold": threshold,
                "think_budget": self.step_review_thinking_budget,
            })
        return super()._model(operation, **request)

    def summarize(self, *args):
        result = super().summarize(*args)
        result["execution_settings"].update(review_settings({
            "step_review_threshold": self.step_review_threshold,
            "step_review_thinking_budget": self.step_review_thinking_budget,
        }))
        return result
