from datasets import load_dataset, Dataset, DatasetDict
from llm_finetuner.utils.logging import log
from llm_finetuner.data.processors import get_data_processor


def load_and_process_data(config, tokenizer) -> DatasetDict:
    """
    加载、处理并分割数据集。
    """
    log.info(f"Loading dataset from: {config.data.path}")

    # 假设数据是CSV格式，可以轻松扩展到JSON, Parquet等
    if config.data.path.endswith('.csv'):
        dataset = load_dataset('csv', data_files=config.data.path)['train']
    else:
        # 这里可以扩展以支持从Hugging Face Hub加载
        # dataset = load_dataset(config.data.path)
        raise NotImplementedError("Currently only supports loading from local CSV files.")

    # 数据预处理
    processor = get_data_processor(tokenizer, config)
    processed_dataset = processor.process(dataset)

    # 将label映射信息附加到processor上，以便后续使用
    if hasattr(processor, 'label2id'):
        processed_dataset.label2id = processor.label2id
        processed_dataset.id2label = processor.id2label

    # 分割数据集为训练集和验证集
    if 'train' in processed_dataset.column_names and 'test' in processed_dataset.column_names:
        # 如果数据集本身已经分割
        return processed_dataset
    else:
        log.info("Splitting dataset into train and validation sets (90/10 split).")
        split_dataset = processed_dataset.train_test_split(test_size=0.1, seed=config.seed)

        # 保持属性传递
        split_dataset['train'].label2id = getattr(processed_dataset, 'label2id', None)
        split_dataset['train'].id2label = getattr(processed_dataset, 'id2label', None)
        split_dataset['test'].label2id = getattr(processed_dataset, 'label2id', None)
        split_dataset['test'].id2label = getattr(processed_dataset, 'id2label', None)

        return DatasetDict({
            'train': split_dataset['train'],
            'eval': split_dataset['test']
        })