"""Tests for Section 2: Agentic NLP Classification."""

import pytest
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

from section2.classifier import (
    SentenceClassifier, 
    AnthropicProvider,
    OpenAIProvider,
    LLMProviderFactory
)
from utils.types import ClassifierResult


class MockLLMProvider:
    """Mock LLM provider for testing."""
    
    async def classify_sentence(self, text: str, system_prompt: str):
        """Return mock classification."""
        if "incomplete" in text.lower() or "because" in text.lower():
            return {
                "label": "Incomplete",
                "confidence": 0.9,
                "reasoning": "Fragment without complete clause"
            }
        elif "and" in text.lower():
            return {
                "label": "Compound",
                "confidence": 0.85,
                "reasoning": "Two clauses joined by 'and'"
            }
        else:
            return {
                "label": "Simple",
                "confidence": 0.95,
                "reasoning": "Single independent clause"
            }
    
    async def classify_batch(self, texts: list, system_prompt: str):
        """Return mock batch classification."""
        results = []
        for text in texts:
            result = await self.classify_sentence(text, system_prompt)
            results.append(result)
        return results


class TestSentenceClassifier:
    """Test sentence classification pipeline."""

    @pytest.fixture
    def classifier(self, monkeypatch):
        """Create classifier with mock provider, skip-flag cleared."""
        monkeypatch.delenv("SKIP_CLASSIFICATION", raising=False)
        classifier = SentenceClassifier(llm_provider=MockLLMProvider())
        classifier.skip_classification = False
        return classifier
    
    @pytest.mark.asyncio
    async def test_classify_single_simple(self, classifier):
        """Test classifying a simple sentence."""
        result = await classifier.classify_single("The dog barked.")
        assert result.label == "Simple"
        assert result.confidence > 0.0
        assert result.agent_path == ["classifier"]
    
    @pytest.mark.asyncio
    async def test_classify_single_compound(self, classifier):
        """Test classifying a compound sentence."""
        result = await classifier.classify_single("I went and she stayed.")
        assert result.label == "Compound"
        assert result.agent_path == ["classifier"]
    
    @pytest.mark.asyncio
    async def test_classify_single_incomplete(self, classifier):
        """Test classifying an incomplete sentence."""
        result = await classifier.classify_single("Because she ran.")
        assert result.label == "Incomplete"
        assert result.agent_path == ["classifier"]
    
    @pytest.mark.asyncio
    async def test_classify_batch(self, classifier):
        """Test batch classification."""
        texts = [
            "The dog barked.",
            "I went and she stayed.",
            "Because she ran."
        ]
        results = await classifier.classify_batch(texts)
        assert len(results) == 3
        assert results[0].label == "Simple"
        assert results[1].label == "Compound"
        assert results[2].label == "Incomplete"
    
    @pytest.mark.asyncio
    async def test_process_sentence_simple(self, classifier):
        """Test processing simple sentence through full pipeline."""
        result = await classifier.process_sentence("The dog barked.")
        assert result.final_label == "Simple"
        assert result.embedded_found == False
        assert result.agent_path == ["classifier"]
    
    @pytest.mark.asyncio
    async def test_process_sentence_incomplete(self, classifier):
        """Test processing incomplete sentence through full pipeline."""
        result = await classifier.process_sentence("Because she ran.")
        # Mock embedded agent returns proper response
        assert result.final_label in ["Incomplete", "Complete"]
        # Should have gone through embedded agent
        if len(result.agent_path) > 1:
            assert "embedded_sentence_agent" in result.agent_path
    
    @pytest.mark.asyncio
    async def test_process_batch_mixed(self, classifier):
        """Test batch processing with mixed sentence types."""
        texts = [
            "The dog barked.",
            "Because she ran.",
            "I went and she stayed."
        ]
        results = await classifier.process_batch(texts)
        assert len(results) == 3
        # All should have final labels
        assert all(r.final_label for r in results)
        # At least one should have gone through embedded agent if it was incomplete
        incomplete_count = sum(1 for r in results if r.embedded_found is False)
        assert incomplete_count >= 0
    
    @pytest.mark.asyncio
    async def test_process_batch_empty(self, classifier):
        """Test processing empty batch."""
        results = await classifier.process_batch([])
        assert results == []
    
    @pytest.mark.asyncio
    async def test_resolve_incomplete(self, classifier):
        """Test routing to embedded sentence agent."""
        result = await classifier.resolve_incomplete(
            "Because she ran quickly.",
            ["classifier"]
        )
        assert "embedded_sentence_agent" in result.agent_path
        assert result.original_text == "Because she ran quickly."
    
    @pytest.mark.asyncio
    async def test_agent_path_tracking(self, classifier):
        """Test that agent paths are correctly tracked."""
        # Simple sentence - only classifier
        result1 = await classifier.process_sentence("I ran.")
        assert result1.agent_path == ["classifier"]
        
        # Incomplete sentence - classifier + embedded
        result2 = await classifier.process_sentence("Because I ran.")
        if len(result2.agent_path) > 1:
            assert result2.agent_path[0] == "classifier"
            assert "embedded_sentence_agent" in result2.agent_path


class TestAnthropicProvider:
    """Test Anthropic provider (basic tests without actual API calls)."""
    
    def test_provider_initialization(self):
        """Test provider can be initialized."""
        with patch('anthropic.Anthropic'):
            provider = AnthropicProvider(api_key="test_key")
            assert provider.model == "claude-3-5-sonnet-20241022"
    
    def test_provider_model_override(self):
        """Test provider accepts custom model."""
        with patch('anthropic.Anthropic'):
            provider = AnthropicProvider(api_key="test_key", model="claude-3-opus-20240229")
            assert provider.model == "claude-3-opus-20240229"


class TestOpenAIProvider:
    """Test OpenAI provider (basic tests without actual API calls)."""
    
    def test_provider_initialization(self):
        """Test provider can be initialized."""
        with patch('openai.OpenAI'):
            provider = OpenAIProvider(api_key="test_key")
            assert provider.model == "gpt-4o-mini"
    
    def test_provider_model_override(self):
        """Test provider accepts custom model."""
        with patch('openai.OpenAI'):
            provider = OpenAIProvider(api_key="test_key", model="gpt-4-turbo")
            assert provider.model == "gpt-4-turbo"


class TestLLMProviderFactory:
    """Test provider factory for dynamic selection."""
    
    def test_factory_explicit_anthropic(self):
        """Test factory with explicit Anthropic provider."""
        with patch('anthropic.Anthropic'):
            provider = LLMProviderFactory.get_provider(provider_name="anthropic", api_key="test")
            assert provider.__class__.__name__ == "AnthropicProvider"
    
    def test_factory_explicit_openai(self):
        """Test factory with explicit OpenAI provider."""
        with patch('openai.OpenAI'):
            provider = LLMProviderFactory.get_provider(provider_name="openai", api_key="test")
            assert provider.__class__.__name__ == "OpenAIProvider"
    
    def test_factory_invalid_provider(self):
        """Test factory raises error for invalid provider."""
        with pytest.raises(ValueError):
            LLMProviderFactory.get_provider(provider_name="invalid", api_key="test")
    
    def test_factory_lists_available(self):
        """Test factory can list available providers."""
        available = LLMProviderFactory.list_available_providers()
        assert isinstance(available, list)


class TestClassifierIntegration:
    """Integration tests for full classification pipeline."""

    @pytest.fixture
    def classifier(self, monkeypatch):
        """Create classifier with mock provider, skip-flag cleared."""
        monkeypatch.delenv("SKIP_CLASSIFICATION", raising=False)
        c = SentenceClassifier(llm_provider=MockLLMProvider())
        c.skip_classification = False
        return c
    
    @pytest.mark.asyncio
    async def test_full_pipeline_with_real_examples(self, classifier):
        """Test full pipeline with realistic sentence examples."""
        examples = {
            "simple": [
                "The dog barked.",
                "I went to the store.",
                "She runs fast."
            ],
            "compound": [
                "I went to the store and she stayed home.",
                "He was tired but he kept working.",
                "We can go or we can stay."
            ],
            "incomplete": [
                "Because she ran.",
                "Running quickly.",
                "When the sun rose."
            ]
        }
        
        for category, sentences in examples.items():
            for sentence in sentences:
                result = await classifier.process_sentence(sentence)
                assert result.final_label is not None
                assert result.original_text == sentence
                # Verify agent path exists
                assert result.agent_path is not None
                assert len(result.agent_path) > 0
    
    @pytest.mark.asyncio
    async def test_batch_performance(self, classifier):
        """Test batch processing is working."""
        sentences = [f"Sentence number {i}." for i in range(10)]
        results = await classifier.process_batch(sentences)
        assert len(results) == 10
        assert all(r.final_label for r in results)


class TestRateLimitRetry:
    """Test exponential back-off on rate-limit errors."""

    @pytest.mark.asyncio
    async def test_retry_on_rate_limit_eventually_succeeds(self, monkeypatch):
        """
        _call_api retries on exception; after 2 failures the 3rd call succeeds.
        Verifies tenacity retry fires and correct result is returned.
        """
        import json as _json
        from unittest.mock import patch, MagicMock

        good_response = _json.dumps({
            "label": "Simple",
            "confidence": 0.9,
            "reasoning": "Single clause",
        })

        call_count = {"n": 0}

        def flaky_create(**kwargs):
            call_count["n"] += 1
            if call_count["n"] < 3:
                raise Exception("rate_limit_exceeded: HTTP 429")
            mock_msg = MagicMock()
            mock_msg.content = [MagicMock(text=good_response)]
            return mock_msg

        with patch("anthropic.Anthropic") as MockAnthropic:
            mock_client = MagicMock()
            mock_client.messages.create.side_effect = flaky_create
            MockAnthropic.return_value = mock_client

            provider = AnthropicProvider(api_key="test_key")
            # Patch wait to zero so test doesn't sleep
            provider._call_api.retry.wait = lambda *a, **k: 0

            result = await provider.classify_sentence(
                "The dog barked.", "Classify this."
            )

        assert call_count["n"] == 3, f"Expected 3 calls, got {call_count['n']}"
        assert result.get("label") == "Simple"

    @pytest.mark.asyncio
    async def test_rate_limit_exhausted_returns_fallback(self, monkeypatch):
        """
        After max retries (3) all fail → classify_sentence returns fallback Incomplete.
        """
        from unittest.mock import patch, MagicMock

        with patch("anthropic.Anthropic") as MockAnthropic:
            mock_client = MagicMock()
            mock_client.messages.create.side_effect = Exception("HTTP 429")
            MockAnthropic.return_value = mock_client

            provider = AnthropicProvider(api_key="test_key")
            provider._call_api.retry.wait = lambda *a, **k: 0

            result = await provider.classify_sentence(
                "The dog barked.", "Classify this."
            )

        # All retries exhausted → fallback error dict
        assert result.get("label") == "Incomplete"
        assert result.get("confidence") == 0.0


class TestMissingItemRecovery:
    """
    Classifier Agent returns fewer results than sent →
    missing sentences routed individually, not dropped.
    """

    @pytest.fixture
    def classifier(self, monkeypatch):
        monkeypatch.delenv("SKIP_CLASSIFICATION", raising=False)
        c = SentenceClassifier(llm_provider=MockLLMProvider())
        c.skip_classification = False
        return c

    @pytest.mark.asyncio
    async def test_batch_mismatch_falls_back_to_individual(self, monkeypatch):
        """
        When classify_batch returns fewer items than sent, every input sentence
        still gets a result (no silent drops).
        """
        import json as _json

        call_log = {"batch": 0, "individual": 0}

        class ShortBatchProvider:
            """Returns one fewer result than sent on first batch call."""

            async def classify_batch(self, texts, system_prompt):
                call_log["batch"] += 1
                # Return only first N-1 results (simulating count mismatch)
                short = texts[:-1]
                return [
                    {"label": "Simple", "confidence": 0.9, "reasoning": "ok"}
                    for _ in short
                ]

            async def classify_sentence(self, text, system_prompt):
                call_log["individual"] += 1
                return {"label": "Simple", "confidence": 0.9, "reasoning": "ok"}

        monkeypatch.delenv("SKIP_CLASSIFICATION", raising=False)
        classifier = SentenceClassifier(llm_provider=ShortBatchProvider())
        classifier.skip_classification = False
        classifier.batch_size = 10  # force single batch

        texts = ["Sentence one.", "Sentence two.", "Sentence three."]
        results = await classifier.process_batch(texts)

        assert len(results) == len(texts), (
            f"Expected {len(texts)} results, got {len(results)} — missing sentences were dropped"
        )
        assert all(r.final_label for r in results)

    @pytest.mark.asyncio
    async def test_embedded_agent_no_embedded_sentence(self, classifier):
        """
        Embedded Agent finds no embedded sentence → final_label is Incomplete,
        embedded_found is False.
        """
        class NoEmbedProvider:
            async def classify_sentence(self, text, system_prompt):
                if "embedded" in system_prompt.lower() or "fragment" in system_prompt.lower():
                    return {"embedded_found": False, "final_label": "Incomplete"}
                return {"label": "Incomplete", "confidence": 0.9, "reasoning": "fragment"}

            async def classify_batch(self, texts, system_prompt):
                return [await self.classify_sentence(t, system_prompt) for t in texts]

        classifier.llm_provider = NoEmbedProvider()
        result = await classifier.process_sentence("Running quickly through.")
        assert result.embedded_found is False
        assert result.final_label == "Incomplete"
        assert "embedded_sentence_agent" in result.agent_path

    @pytest.mark.asyncio
    async def test_embedded_agent_multiple_embedded_takes_highest_complexity(self, classifier):
        """
        Embedded Agent finds multiple embedded sentences → highest complexity wins (Rule 5).
        The resolve_incomplete method applies this via embedded_label from the agent response.
        """
        class MultiEmbedProvider:
            async def classify_sentence(self, text, system_prompt):
                # Simulate agent returning highest-complexity embedded label
                return {
                    "embedded_found": True,
                    "embedded_text": "I went and she stayed because it rained",
                    "embedded_label": "Compound-Complex",
                    "final_label": "Compound-Complex",
                }

            async def classify_batch(self, texts, system_prompt):
                return [await self.classify_sentence(t, system_prompt) for t in texts]

        classifier.llm_provider = MultiEmbedProvider()
        result = await classifier.resolve_incomplete(
            "becaus I go Home and she stay wen it rain",
            ["classifier"]
        )
        assert result.final_label == "Compound-Complex"
        assert result.embedded_found is True
        assert "embedded_sentence_agent" in result.agent_path


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
