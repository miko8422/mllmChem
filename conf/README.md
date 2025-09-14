Here is an template of our used LLamaFactory tuning yaml file. For each model we published, we've also attached our yaml file with it, and we also have an template of our merge configuration here.

Replace the <model-name> with your actual model name, as well as the <dataset-name>.


Files:
	merge_lora.yaml: our merge lora yaml file setting.
	mol-instruct-llava3.yaml: our tuning llava3 base model with text only from mol-instruct.
	mol-instruct-text.yaml: our reproduce version of mol-instruct of using llama3 as base-model.
	mol-instruct-base-llava3.yaml: This one can ignore, this is the config of using mol-instruct(llama3) as base and then add CLIP Vision Encoder to it to build a llava3 model for vision tuning.
	frpc.ini FRP setting file, can directly connect AWS server with "./frpc -c frpc.ini". Note: need to install frp-0.51.3