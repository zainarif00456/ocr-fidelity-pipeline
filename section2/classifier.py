"""Sentence classifier with agentic NLP pipeline."""

import asyncio
import json
import logging
import time
from typing import List, Dict, Optional, Literal
from pathlib import Path
import os
from dotenv import load_dotenv

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)

from utils.types import ClassifierResult, FinalResult

logger = logging.getLogger(__name__)
load_dotenv()


class LLMProvider:
    """Abstract LLM provider interface."""
    
    async def classify_sentence(self, text: str, system_prompt: str) -> Dict:
        """Classify a sentence and return JSON response."""
        raise NotImplementedError
    
    async def classify_batch(self, texts: List[str], system_prompt: str) -> List[Dict]:
        """Classify multiple sentences."""
        raise NotImplementedError


class AnthropicProvider(LLMProvider):
    """Claude provider via Anthropic SDK."""
    
    def __init__(self, model: str = "claude-3-5-sonnet-20241022", api_key: Optional[str] = None, **kwargs):
        try:
            from anthropic import Anthropic
            self.Anthropic = Anthropic
        except ImportError:
            raise ImportError("Anthropic SDK not installed. Install with: pip install anthropic")
        
        # Don't pass kwargs to Anthropic client
        self.client = self.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        self.model = model
        self.provider_name = "Anthropic (Claude)"
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        retry=retry_if_exception_type(Exception)
    )
    def _call_api(self, system_prompt: str, user_message: str) -> str:
        """Call Claude API with retry logic."""
        message = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_message}
            ]
        )
        return message.content[0].text
    
    async def classify_sentence(self, text: str, system_prompt: str) -> Dict:
        """Classify a single sentence."""
        try:
            response_text = self._call_api(system_prompt, text)
            result = json.loads(response_text)
            return result
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response from Anthropic")
            return {
                "label": "Incomplete",
                "confidence": 0.0,
                "reasoning": f"Failed to parse classifier response: {str(e)}"
            }
        except Exception as e:
            logger.error(f"Anthropic classifier error: {str(e)}")
            return {
                "label": "Incomplete",
                "confidence": 0.0,
                "reasoning": f"Classifier error: {str(e)}"
            }
    
    async def classify_batch(self, texts: List[str], system_prompt: str) -> List[Dict]:
        """Classify multiple sentences (sends as array for efficiency)."""
        if not texts:
            return []
        
        batch_message = f"Classify these {len(texts)} sentences. Return a JSON array with one result per sentence.\n\n"
        for i, text in enumerate(texts, 1):
            batch_message += f"{i}. {text}\n"
        
        try:
            response_text = self._call_api(system_prompt, batch_message)
            results = json.loads(response_text)
            
            if isinstance(results, list) and len(results) == len(texts):
                return results
            
            logger.warning(f"Batch response count mismatch, falling back to individual calls")
            return await self._classify_individual(texts, system_prompt)
        
        except Exception as e:
            logger.error(f"Batch classification failed: {str(e)}, falling back to individual")
            return await self._classify_individual(texts, system_prompt)
    
    async def _classify_individual(self, texts: List[str], system_prompt: str) -> List[Dict]:
        """Fallback: classify texts individually."""
        results = []
        for text in texts:
            result = await self.classify_sentence(text, system_prompt)
            results.append(result)
        return results


class OpenAIProvider(LLMProvider):
    """GPT provider via OpenAI SDK."""
    
    def __init__(self, model: str = "gpt-4o-mini", api_key: Optional[str] = None, **kwargs):
        try:
            from openai import OpenAI
            self.OpenAI = OpenAI
        except ImportError:
            raise ImportError("OpenAI SDK not installed. Install with: pip install openai")
        
        self.client = self.OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.provider_name = "OpenAI (GPT)"
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        retry=retry_if_exception_type(Exception)
    )
    def _call_api(self, system_prompt: str, user_message: str) -> str:
        """Call OpenAI API with retry logic."""
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=0.3
        )
        return response.choices[0].message.content
    
    async def classify_sentence(self, text: str, system_prompt: str) -> Dict:
        """Classify a single sentence."""
        try:
            response_text = self._call_api(system_prompt, text)
            result = json.loads(response_text)
            return result
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response from OpenAI")
            return {
                "label": "Incomplete",
                "confidence": 0.0,
                "reasoning": f"Failed to parse classifier response: {str(e)}"
            }
        except Exception as e:
            logger.error(f"OpenAI classifier error: {str(e)}")
            return {
                "label": "Incomplete",
                "confidence": 0.0,
                "reasoning": f"Classifier error: {str(e)}"
            }
    
    async def classify_batch(self, texts: List[str], system_prompt: str) -> List[Dict]:
        """Classify multiple sentences (sends as array for efficiency)."""
        if not texts:
            return []
        
        batch_message = f"Classify these {len(texts)} sentences. Return a JSON array with one result per sentence.\n\n"
        for i, text in enumerate(texts, 1):
            batch_message += f"{i}. {text}\n"
        
        try:
            response_text = self._call_api(system_prompt, batch_message)
            results = json.loads(response_text)
            
            if isinstance(results, list) and len(results) == len(texts):
                return results
            
            logger.warning(f"Batch response count mismatch, falling back to individual calls")
            return await self._classify_individual(texts, system_prompt)
        
        except Exception as e:
            logger.error(f"Batch classification failed: {str(e)}, falling back to individual")
            return await self._classify_individual(texts, system_prompt)
    
    async def _classify_individual(self, texts: List[str], system_prompt: str) -> List[Dict]:
        """Fallback: classify texts individually."""
        results = []
        for text in texts:
            result = await self.classify_sentence(text, system_prompt)
            results.append(result)
        return results


class LLMProviderFactory:
    """Factory for creating LLM providers based on environment configuration."""
    
    @staticmethod
    def get_provider(provider_name: Optional[str] = None, **kwargs) -> LLMProvider:
        """
        Get an LLM provider based on configuration.
        
        Priority:
        1. Explicit provider_name parameter
        2. LLM_PROVIDER env variable
        3. Auto-detect available keys (ANTHROPIC_API_KEY, OPENAI_API_KEY)
        4. Default to Anthropic if available
        
        Args:
            provider_name: Explicit provider name ('anthropic' or 'openai')
            **kwargs: Additional arguments to pass to provider
            
        Returns:
            Configured LLM provider instance
        """
        selected_provider = None
        
        if provider_name:
            selected_provider = provider_name.lower()
            logger.debug(f"Using explicit provider: {selected_provider}")
        else:
            # Check env variable
            env_provider = os.getenv("LLM_PROVIDER", "").lower()
            if env_provider in ["anthropic", "openai", "claude", "gpt"]:
                if env_provider in ["claude"]:
                    selected_provider = "anthropic"
                elif env_provider in ["gpt"]:
                    selected_provider = "openai"
                else:
                    selected_provider = env_provider
                logger.debug(f"Using LLM_PROVIDER env var: {selected_provider}")
            else:
                # Auto-detect based on available keys
                anthropic_key = os.getenv("ANTHROPIC_API_KEY")
                openai_key = os.getenv("OPENAI_API_KEY")
                
                if openai_key:
                    selected_provider = "openai"
                    logger.debug(f"Auto-detected OpenAI (OPENAI_API_KEY set)")
                elif anthropic_key:
                    selected_provider = "anthropic"
                    logger.debug(f"Auto-detected Anthropic (ANTHROPIC_API_KEY set)")
                else:
                    selected_provider = "anthropic"
                    logger.debug(f"Defaulting to Anthropic (no keys found)")
        
        # Create provider
        if selected_provider == "anthropic":
            try:
                logger.info("Initializing Anthropic provider")
                return AnthropicProvider()
            except ImportError as e:
                logger.error(f"Anthropic SDK not available: {e}")
                raise
            except Exception as e:
                logger.error(f"Failed to initialize Anthropic provider: {e}")
                raise
        
        elif selected_provider == "openai":
            try:
                logger.info("Initializing OpenAI provider")
                return OpenAIProvider()
            except ImportError as e:
                logger.error(f"OpenAI SDK not available: {e}")
                raise
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI provider: {e}")
                raise
        
        else:
            raise ValueError(f"Unknown provider: {selected_provider}. Use 'anthropic' or 'openai'")
    
    @staticmethod
    def list_available_providers() -> List[str]:
        """List available providers based on installed SDKs and env keys."""
        available = []
        
        try:
            import anthropic
            if os.getenv("ANTHROPIC_API_KEY"):
                available.append("anthropic")
        except ImportError:
            pass
        
        try:
            import openai
            if os.getenv("OPENAI_API_KEY"):
                available.append("openai")
        except ImportError:
            pass
        
        return available


class SentenceClassifier:
    """Orchestrates sentence classification with routing to embedded sentence agent."""
    
    def __init__(self, llm_provider: Optional[LLMProvider] = None, provider_name: Optional[str] = None):
        """
        Initialize classifier with optional provider.
        
        Args:
            llm_provider: Explicit provider instance (for testing)
            provider_name: Provider name ('anthropic' or 'openai')
                          If None, auto-detects based on env config
        """
        if llm_provider:
            self.llm_provider = llm_provider
            logger.info(f"Using explicit LLM provider: {llm_provider.__class__.__name__}")
        else:
            self.llm_provider = LLMProviderFactory.get_provider(provider_name)
            logger.info(f"Using LLM provider: {self.llm_provider.provider_name}")
        
        # Rate limiting configuration
        self.request_delay = float(os.getenv('LLM_REQUEST_DELAY', '0.5'))  # seconds between requests
        self.batch_size = int(os.getenv('LLM_BATCH_SIZE', '5'))  # sentences per batch
        self.skip_classification = os.getenv('SKIP_CLASSIFICATION', 'false').lower() in ['true', '1', 'yes']
        
        if self.skip_classification:
            logger.warning("⏭️  SKIP_CLASSIFICATION=true: Classification will be skipped")
        if self.request_delay > 0:
            logger.info(f"Rate limiting enabled: {self.request_delay}s delay between requests")
        if self.batch_size < 10:
            logger.info(f"Using small batch size: {self.batch_size} sentences per API call")
        
        self.classifier_prompt = self._load_prompt("prompts/classifier_agent.md")
        self.embedded_sentence_prompt = self._load_prompt("prompts/embedded_sentence_agent.md")
    
    @staticmethod
    def _load_prompt(path: str) -> str:
        """Load system prompt from file."""
        try:
            with open(path, 'r') as f:
                return f.read().strip()
        except FileNotFoundError:
            logger.warning(f"Prompt file not found: {path}, using default")
            return "You are a helpful assistant."
    
    async def classify_single(self, text: str) -> ClassifierResult:
        """Classify a single sentence."""
        logger.debug(f"Classifying single sentence: {text[:50]}...")
        
        result = await self.llm_provider.classify_sentence(
            text, 
            self.classifier_prompt
        )
        
        return ClassifierResult(
            text=text,
            label=result.get("label", "Incomplete"),
            confidence=result.get("confidence", 0.0),
            reasoning=result.get("reasoning", ""),
            agent_path=["classifier"]
        )
    
    async def classify_batch(self, texts: List[str]) -> List[ClassifierResult]:
        """Classify multiple sentences in one API call.

        If the provider returns fewer results than sent, missing sentences are
        identified by index and re-routed individually rather than dropped.
        """
        logger.debug(f"Classifying batch of {len(texts)} sentences")

        if not texts:
            return []

        raw_results = await self.llm_provider.classify_batch(
            texts,
            self.classifier_prompt
        )

        # Detect count mismatch — route missing sentences individually
        if len(raw_results) != len(texts):
            logger.warning(
                "Classifier returned %d results for %d sentences — re-routing missing sentences",
                len(raw_results), len(texts),
            )
            present_results = list(raw_results)
            # Build results for sentences that got a response
            classifier_results: List[ClassifierResult] = []
            for i, text in enumerate(texts):
                if i < len(present_results) and isinstance(present_results[i], dict):
                    r = present_results[i]
                    classifier_results.append(ClassifierResult(
                        text=text,
                        label=r.get("label", "Incomplete"),
                        confidence=r.get("confidence", 0.0),
                        reasoning=r.get("reasoning", ""),
                        agent_path=["classifier"],
                    ))
                else:
                    # Missing — classify individually
                    logger.info("Re-routing missing sentence index %d individually: %r", i, text[:50])
                    individual = await self.llm_provider.classify_sentence(
                        text, self.classifier_prompt
                    )
                    classifier_results.append(ClassifierResult(
                        text=text,
                        label=individual.get("label", "Incomplete"),
                        confidence=individual.get("confidence", 0.0),
                        reasoning=individual.get("reasoning", "recovered individually"),
                        agent_path=["classifier"],
                    ))
            return classifier_results

        classifier_results = []
        for i, (text, result) in enumerate(zip(texts, raw_results)):
            if isinstance(result, dict):
                classifier_results.append(ClassifierResult(
                    text=text,
                    label=result.get("label", "Incomplete"),
                    confidence=result.get("confidence", 0.0),
                    reasoning=result.get("reasoning", ""),
                    agent_path=["classifier"]
                ))
            else:
                logger.error(f"Unexpected result format for index {i}")
                classifier_results.append(ClassifierResult(
                    text=text,
                    label="Incomplete",
                    confidence=0.0,
                    reasoning="Failed to parse result",
                    agent_path=["classifier"]
                ))

        return classifier_results
    
    async def resolve_incomplete(self, text: str, original_path: List[str]) -> FinalResult:
        """Route incomplete sentence to embedded sentence agent."""
        logger.debug(f"Resolving incomplete sentence: {text[:50]}...")
        
        result = await self.llm_provider.classify_sentence(
            text,
            self.embedded_sentence_prompt
        )
        
        agent_path = original_path + ["embedded_sentence_agent"]

        embedded_found = result.get("embedded_found", False)
        embedded_label = result.get("embedded_label")

        # final_label must be a valid category label, not "Complete"
        # When embedded sentence found, its type IS the final label (Rule 3)
        # When not found, Incomplete is the final label (Rule 4)
        if embedded_found and embedded_label:
            final_label = embedded_label
        else:
            final_label = "Incomplete"

        return FinalResult(
            original_text=text,
            final_label=final_label,
            confidence=result.get("confidence", 0.5),
            embedded_found=embedded_found,
            embedded_text=result.get("embedded_text"),
            embedded_label=embedded_label,
            agent_path=agent_path
        )
    
    async def process_sentence(self, text: str) -> FinalResult:
        """Process a single sentence through the full pipeline."""
        classifier_result = await self.classify_single(text)
        
        if classifier_result.label == "Incomplete":
            final_result = await self.resolve_incomplete(
                text,
                classifier_result.agent_path
            )
            return final_result
        
        return FinalResult(
            original_text=text,
            final_label=classifier_result.label,
            confidence=classifier_result.confidence,
            embedded_found=False,
            embedded_text=None,
            embedded_label=None,
            agent_path=classifier_result.agent_path
        )
    
    async def process_batch(self, texts: List[str]) -> List[FinalResult]:
        """Process multiple sentences through the full pipeline with rate limiting."""
        logger.info(f"Processing batch of {len(texts)} sentences")
        
        if not texts:
            return []
        
        if self.skip_classification:
            logger.info(f"⏭️  Skipping classification for {len(texts)} sentences (SKIP_CLASSIFICATION=true)")
            return []
        
        # Split into smaller batches to respect rate limits
        all_classifier_results = []
        num_batches = (len(texts) + self.batch_size - 1) // self.batch_size
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * self.batch_size
            end_idx = min(start_idx + self.batch_size, len(texts))
            batch_texts = texts[start_idx:end_idx]
            
            logger.info(f"Processing batch {batch_idx + 1}/{num_batches} ({len(batch_texts)} sentences)")
            
            batch_results = await self.classify_batch(batch_texts)
            all_classifier_results.extend(batch_results)
            
            # Add delay between batches (except after last batch)
            if batch_idx < num_batches - 1 and self.request_delay > 0:
                logger.debug(f"Rate limiting: waiting {self.request_delay}s before next batch")
                await asyncio.sleep(self.request_delay)
        
        classifier_results = all_classifier_results
        
        incomplete_indices = [
            i for i, result in enumerate(classifier_results)
            if result.label == "Incomplete"
        ]
        
        final_results = []
        
        for i, classifier_result in enumerate(classifier_results):
            if i in incomplete_indices:
                final_result = await self.resolve_incomplete(
                    classifier_result.text,
                    classifier_result.agent_path
                )
            else:
                final_result = FinalResult(
                    original_text=classifier_result.text,
                    final_label=classifier_result.label,
                    confidence=classifier_result.confidence,
                    embedded_found=False,
                    embedded_text=None,
                    embedded_label=None,
                    agent_path=classifier_result.agent_path
                )
            
            final_results.append(final_result)
        
        return final_results


async def classify_simple(texts: List[str], provider: Optional[str] = None) -> List[Dict]:
    """
    Standalone function to classify sentences.
    
    Args:
        texts: List of sentences to classify
        provider: Optional provider name ('anthropic' or 'openai')
        
    Returns:
        List of classification results
    """
    classifier = SentenceClassifier(provider_name=provider)
    results = await classifier.process_batch(texts)
    
    return [
        {
            'text': r.original_text,
            'final_label': r.final_label,
            'confidence': r.confidence,
            'embedded_found': r.embedded_found,
            'embedded_text': r.embedded_text,
            'embedded_label': r.embedded_label,
            'agent_path': r.agent_path
        }
        for r in results
    ]
