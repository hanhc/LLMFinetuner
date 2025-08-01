# 1.安装依赖
```bash
pip install -r requirements.txt
```

# 2.训练模型 
## 示例1: QLoRA + 生成式
```bash
python run_finetuning.py --config ./configs/text_classification_qlora_generative.yaml
```
## 示例2：LoRA + 分类头
```bash
python run_finetuning.py --config ./configs/text_classification_lora_head.yaml
```    


# 3. 使用模型进行推理 
## 示例1:
由于这是PEFT模型，需要提供基础模型路径。
```bash
python inference.py \
    --model_path ./outputs/qwen1.5-0.5b-qlora-generative/final_model/ \
    --task_type generative \
    --base_model qwen/Qwen1.5-0.5B-Chat \
    --text "这个新发布的手机真是太惊艳了！"
```
## 示例2:
```bash
python inference.py \
    --model_path ./outputs/qwen1.5-0.5b-lora-head/final_model/ \
    --task_type classification_head \
    --base_model qwen/Qwen1.5-0.5B \
    --text "我的电脑又蓝屏了，烦死了！"
```