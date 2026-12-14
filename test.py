from transformers import AutoConfig

path = "/data/efs/hanieh/ling3.2/Ling-3.2-air-bf16-text-8l"
config = AutoConfig.from_pretrained(path, trust_remote_code=True)

print(type(config).__name__)
print(config.model_type)
print(config.text_config.num_hidden_layers)