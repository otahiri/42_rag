"""Answer generation with the Qwen causal language model."""

from pathlib import Path
import logging
from src import MinimalSource
from src.models import CliError
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel


class ModelInterface:
    """Load Qwen and generate answers grounded in retrieved sources."""

    def __init__(self) -> None:
        """Load the default model and tokenizer."""
        self._model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-0.6B"
        )

        self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
        self.context_length: int = 32768

    def get_valid_resources(
        self, one_shot: str, base_prompt: str, resources: list[MinimalSource]
    ) -> str:
        """Build a source context that fits in the model context window.

        Args:
            one_shot: Example prompt and answer used for one-shot formatting.
            base_prompt: Prompt text containing the user's question.
            resources: Candidate source spans.

        Returns:
            Newline-separated source text that fits the token budget.

        Raises:
            CliError: If the resources exceed the context length.
        """
        one_shot_len = (
            self.tokenizer([one_shot], return_tensors="pt")
            .to(self._model.device)
            .input_ids.shape[1]
        )
        base_prompt_len = (
            self.tokenizer([base_prompt], return_tensors="pt")
            .to(self._model.device)
            .input_ids.shape[1]
        )
        if one_shot_len + base_prompt_len > self.context_length:
            raise CliError("query is way to long please use shorter query")
        valid_resources: list[str] = []
        total_len = one_shot_len + base_prompt_len
        for resource in resources:
            try:
                start_idx = resource.first_character_index
                end_idx = resource.last_character_index
                resource_path = Path(resource.file_path)
                resources_txt = resource_path.read_text()[
                    start_idx: end_idx
                ]
                current_len = (
                    self.tokenizer([resources_txt], return_tensors="pt")
                    .to(self._model.device)
                    .input_ids.shape[1]
                )
            except OSError:
                logging.warning("could not read resource file")
                continue
            total_len += current_len
            if total_len < self.context_length:
                valid_resources.append(resources_txt)

        return "\n".join(valid_resources)

    def answer(self, query: str, resources: list[MinimalSource]) -> str:
        """Generate an answer for a query using retrieved source context.

        Args:
            query: User question.
            resources: Retrieved source spans.

        Returns:
            Generated answer text.
        """
        instructions = (
            "be as precise as possible and address the question directly."
        )

        dummy_resource = "Linux is an open source kernel made by the\
famous programmer linus trovado"
        one_shot = f""" {instructions}
        <resources>{dummy_resource}</resources>
        <question>who made Linux</question>
        <answer>linus trovado</answer>
        """
        base_prompt = f"""
        <question>{query}</question>
        <answer> """
        valid_resources = self.get_valid_resources(
            one_shot, base_prompt, resources
        )
        final_prompt = self.tokenizer(
            [
                one_shot
                + f"<resources>{valid_resources}</resources>"
                + base_prompt
            ],
            return_tensors="pt",
        ).to(self._model.device)
        input_len = final_prompt.input_ids.shape[1]
        tensors = self._model.generate(
            **final_prompt,
            max_new_tokens=1000,
            stop_strings=["</answer>"],
            tokenizer=self.tokenizer,
        )
        answer = self.tokenizer.decode(
            tensors[0][input_len:], skip_special_tokens=True
        )
        return str(answer.replace("</answer>", "").strip())
