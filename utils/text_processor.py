"""
Text Processing Utilities
Handles text formatting, prompting, and tokenization for ESL scoring system
"""

import torch
from typing import List, Dict, Tuple
from transformers import AutoTokenizer


class TextProcessor:
    """
    Text processor with improved prompting and structured formatting
    """

    def __init__(self,
                 base_prompt="The following is a spoken English response by a non-native speaker.",
                 question_type_map=None,
                 criterion_prompts=None):
        """
        Args:
            base_prompt: Base instruction prompt
            question_type_map: Dictionary mapping question type ID to description
            criterion_prompts: Dictionary mapping criterion name to prompt
        """
        self.base_prompt = base_prompt

        # Default question type descriptions
        self.question_type_map = question_type_map or {
            1: "Social Interaction: Answer several questions about familiar topics",
            2: "Solution Discussion: Choose one option from a situation and justify your choice",
            3: "Topic Development: Present a given topic with supporting ideas and answer follow-up questions"
        }

        # Default criterion prompts
        self.criterion_prompts = criterion_prompts or {
            'grammar': "Evaluate the grammatical accuracy and variety of structures used",
            'vocabulary': "Assess the range and appropriateness of vocabulary",
            'fluency': "Rate the smoothness and natural flow of speech",
            'pronunciation': "Judge the clarity and accuracy of pronunciation",
            'content': "Evaluate the relevance and development of ideas",
            'final': "Provide an overall speaking proficiency score"
        }

    def format_single_response(self, text: str, question_type: int) -> str:
        """
        Format a single response with question type information

        Args:
            text: Transcript text
            question_type: Question type ID (1, 2, or 3)

        Returns:
            Formatted text
        """
        qtype_desc = self.question_type_map.get(question_type, "Unknown question type")
        return f"<|question_type_{question_type}|> {qtype_desc}: {text}"

    def format_candidate_responses(self,
                                   texts: List[str],
                                   question_types: List[int],
                                   criterion: str = 'grammar') -> str:
        """
        Format all responses from a candidate with proper structure

        Args:
            texts: List of 3 transcript texts
            question_types: List of 3 question type IDs
            criterion: Scoring criterion

        Returns:
            Fully formatted prompt
        """
        # Format each response
        formatted_responses = []
        for text, qtype in zip(texts, question_types):
            formatted = self.format_single_response(text, qtype)
            formatted_responses.append(formatted)

        # Combine with base prompt and criterion
        full_prompt = f"{self.base_prompt}\n\n"
        full_prompt += " <|sep|> ".join(formatted_responses)

        # Add criterion instruction
        criterion_instruction = self.criterion_prompts.get(criterion, f"Grade the {criterion} score")
        full_prompt += f"\n\n<|criterion|> {criterion.upper()}: {criterion_instruction}"

        return full_prompt

    def format_batch(self,
                    batch_texts: List[List[str]],
                    batch_question_types: List[List[int]],
                    criterion: str = 'grammar') -> List[str]:
        """
        Format a batch of candidates

        Args:
            batch_texts: List of candidates, each with 3 texts
            batch_question_types: List of candidates, each with 3 question types
            criterion: Scoring criterion

        Returns:
            List of formatted prompts
        """
        formatted_batch = []
        for texts, qtypes in zip(batch_texts, batch_question_types):
            formatted = self.format_candidate_responses(texts, qtypes, criterion)
            formatted_batch.append(formatted)

        return formatted_batch

    def tokenize_batch(self,
                      texts: List[str],
                      tokenizer: AutoTokenizer,
                      max_length: int = 8192,
                      padding: bool = True,
                      truncation: bool = True,
                      return_tensors: str = 'pt') -> Dict[str, torch.Tensor]:
        """
        Tokenize a batch of texts

        Args:
            texts: List of text strings
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
            padding: Whether to pad sequences
            truncation: Whether to truncate sequences
            return_tensors: Return type ('pt' for PyTorch)

        Returns:
            Dictionary with input_ids and attention_mask
        """
        encoded = tokenizer(
            texts,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors=return_tensors,
            add_special_tokens=True
        )

        return {
            'input_ids': encoded['input_ids'],
            'attention_mask': encoded['attention_mask']
        }


class SimpleTextProcessor:
    """
    Simpler text processor that maintains backward compatibility
    """

    def __init__(self, criterion='grammar'):
        self.criterion = criterion
        self.text_prefix = f"The following is a spoken English response by a non-native speaker. Grade the {criterion} score based on the transcript below:"

        self.question_type_map = {
            1: "Social Interaction: Answer several questions about familiar topics",
            2: "Solution Discussion: Choose one option from a situation and justify your choice",
            3: "Topic Development: Present a given topic with supporting ideas and answer follow-up questions"
        }

    def format_text(self, texts: List[str], question_types: List[int]) -> str:
        """
        Simple formatting compatible with original dataset

        Args:
            texts: List of 3 texts
            question_types: List of 3 question types

        Returns:
            Formatted text
        """
        formatted_parts = []
        for text, qtype in zip(texts, question_types):
            qtype_desc = self.question_type_map.get(qtype, '')
            formatted_parts.append(f"{self.text_prefix} [Question Type: {qtype_desc}] {text}")

        return " [SEP] ".join(formatted_parts)


# Helper functions for text cleaning and processing

def clean_transcript(text: str) -> str:
    """
    Clean transcript text
    - Remove excessive whitespace
    - Normalize punctuation
    - Remove special characters

    Args:
        text: Raw transcript

    Returns:
        Cleaned text
    """
    import re

    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)

    # Normalize quotes
    text = text.replace('"', '"').replace('"', '"')
    text = text.replace("'", "'").replace("'", "'")

    # Remove special markers like [REPEAT]
    text = re.sub(r'\[.*?\]', '', text)

    # Strip leading/trailing whitespace
    text = text.strip()

    return text


def count_words(text: str) -> int:
    """Count words in text"""
    return len(text.split())


def get_text_statistics(text: str) -> Dict[str, int]:
    """
    Get basic statistics about text

    Returns:
        Dictionary with word_count, char_count, sentence_count
    """
    import re

    word_count = count_words(text)
    char_count = len(text)

    # Rough sentence count (split by . ! ?)
    sentences = re.split(r'[.!?]+', text)
    sentence_count = len([s for s in sentences if s.strip()])

    return {
        'word_count': word_count,
        'char_count': char_count,
        'sentence_count': sentence_count,
        'avg_words_per_sentence': word_count / max(sentence_count, 1)
    }


if __name__ == "__main__":
    # Test text processor
    print("=== Testing Text Processor ===\n")

    # Create processor
    processor = TextProcessor()

    # Test data
    texts = [
        "Hello, my name is John. I am from Vietnam.",
        "I would choose option A because it is more practical and cost-effective.",
        "Climate change is a serious issue. We need to reduce carbon emissions."
    ]
    question_types = [1, 2, 3]
    criterion = 'grammar'

    # Format single candidate
    formatted = processor.format_candidate_responses(texts, question_types, criterion)
    print("Formatted prompt:")
    print(formatted)
    print(f"\nLength: {len(formatted)} characters")

    # Test batch formatting
    print("\n" + "="*60)
    batch_texts = [texts, texts]
    batch_qtypes = [question_types, question_types]

    formatted_batch = processor.format_batch(batch_texts, batch_qtypes, criterion)
    print(f"Formatted batch of {len(formatted_batch)} candidates")

    # Test tokenization
    print("\n" + "="*60)
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct', trust_remote_code=True)
        tokens = processor.tokenize_batch(formatted_batch, tokenizer, max_length=2048)
        print(f"Tokenized shape: {tokens['input_ids'].shape}")
        print(f"Attention mask shape: {tokens['attention_mask'].shape}")
    except Exception as e:
        print(f"Tokenizer test skipped: {e}")

    # Test text statistics
    print("\n" + "="*60)
    stats = get_text_statistics(texts[0])
    print(f"Text statistics: {stats}")

    print("\n✅ Text processor tested successfully!")
