
# This is for convert style of the dataset to sharegpt4v share-captioner_coco_lcs_sam_1246k_1107.json format

import json

with open(f"./datasets/trainingset/trainingset/OCSR0_MDG10_FRP10_RT10_RP10_PP10/OCSR0_MDG10_FRP10_RT10_RP10_PP10.json", 'r', encoding='utf-8') as f:
    old_dataset = json.loads(f.read())

new_dataset = []
for line in old_dataset:
    if len(line['images']) != 1:
        raise ValueError(f"There are {len(line['images'])} of images!")
    new_dataset.append({
        "id": line['images'][0].split('/')[-1].replace('.png', ''),
        "image": line['images'][0],
        "conversations": [
            {
                "from": "human",
                "value": line['messages'][0]['content']
            },
            {
                "from": "gpt",
                "value": line['messages'][1]['content']
            }
        ]
    })

with open(f"./datasets/trainingset/trainingset/OCSR0_MDG10_FRP10_RT10_RP10_PP10/sharegpt4v/OCSR0_MDG10_FRP10_RT10_RP10_PP10.json", 'w', encoding='utf-8') as f:
    f.write(json.dumps(new_dataset, indent=2))