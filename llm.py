from typing import Any, List, Mapping, Optional
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM

class CustomMockLLM(LLM):
    """A custom mock LLM that returns the first retrieved document."""

    @property
    def _llm_type(self) -> str:
        return "custom_mock"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        # The prompt is a string that includes the context and the question.
        # We need to extract the context from the prompt.
        context_marker = "Answer the question based only on the following context:"
        question_marker = "Question:"

        context_start = prompt.find(context_marker) + len(context_marker)
        context_end = prompt.find(question_marker)

        context = prompt[context_start:context_end].strip()

        if context:
            # Return the first part of the context as the response.
            return context.split('\n')[0]

        return "No context provided."

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        """Get the identifying parameters."""
        return {}
