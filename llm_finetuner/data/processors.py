import torch
from abc import ABC, abstractmethod
from datasets import Dataset
from llm_finetuner.utils.logging import log


class BaseDataProcessor(ABC):
    """数据处理器基类"""

    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.config = config
        self.text_column = config.data.text_column
        self.label_column = config.data.label_column

    @abstractmethod
    def process(self, dataset: Dataset) -> Dataset:
        pass


class SequenceClassificationProcessor(BaseDataProcessor):
    """序列分类任务处理器（单标签/多标签）"""

    def process(self, dataset: Dataset) -> Dataset:
        log.info("Processing data for Sequence Classification task.")
        if self.label_column not in dataset.column_names:
            raise ValueError(f"Label column '{self.label_column}' not found in dataset.")

        # 创建标签到ID的映射
        labels = sorted(list(set(dataset[self.label_column])))
        self.label2id = {label: i for i, label in enumerate(labels)}
        self.id2label = {i: label for i, label in enumerate(labels)}
        log.info(f"Label mapping: {self.label2id}")

        def preprocess_function(examples):
            # 确保输入是字符串
            texts = [str(text) for text in examples[self.text_column]]
            tokenized_inputs = self.tokenizer(
                texts,
                truncation=True,
                padding="max_length",
                max_length=self.config.tokenizer.max_length
            )
            # 将标签转换为ID
            tokenized_inputs["labels"] = [self.label2id[label] for label in examples[self.label_column]]
            return tokenized_inputs

        processed_dataset = dataset.map(preprocess_function, batched=True)
        return processed_dataset


class GenerativeClassificationProcessor(BaseDataProcessor):
    """生成式分类任务处理器"""

    def _build_prompt(self, text: str, label: str = None) -> str:
        # 使用Qwen1.5的聊天模板
        # 参考: https://huggingface.co/qwen/Qwen1.5-0.5B-Chat
        messages = [
            {"role": "system",
             "content": "你是一个专业的文本分类助手。请根据提供的文本，从给定的标签中选择一个最合适的。"},
            {"role": "user",
             "content": f"文本: \"{text}\"\n从以下标签中选择: [{', '.join(self.config.data.label_mapping.keys())}]"}
        ]
        if label:
            messages.append({"role": "assistant", "content": label})

        # apply_chat_template 会自动处理特殊token（如<|im_start|>）和角色
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True if not label else False
        )
        return prompt

    def process(self, dataset: Dataset) -> Dataset:
        log.info("Processing data for Generative Classification task.")

        def preprocess_function(examples):
            prompts = [self._build_prompt(text, label) for text, label in
                       zip(examples[self.text_column], examples[self.label_column])]

            # 对整个prompt进行分词
            tokenized_inputs = self.tokenizer(
                prompts,
                truncation=True,
                padding="max_length",
                max_length=self.config.tokenizer.max_length
            )
            # 在生成式任务中，labels就是input_ids本身
            tokenized_inputs["labels"] = tokenized_inputs["input_ids"]
            return tokenized_inputs

        processed_dataset = dataset.map(preprocess_function, batched=True)
        return processed_dataset


def get_data_processor(tokenizer, config) -> BaseDataProcessor:
    """数据处理器工厂"""
    task_type = config.data.task_type
    log.info(f"Initializing data processor for task: {task_type}")

    if task_type in ["single_label_classification", "multi_label_classification"]:
        return SequenceClassificationProcessor(tokenizer, config)
    elif task_type == "generative_classification":
        return GenerativeClassificationProcessor(tokenizer, config)
    else:
        raise ValueError(f"Unsupported task type: {task_type}")