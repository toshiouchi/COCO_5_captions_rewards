# A module that calculates a reward based on the five captions in the COCO dataset.

## Motivation for creating the module

I am working on reinforcement learning for image captioning using the MS-COCO dataset. In the validation phase, the initial reward value for each Optuna trial—assuming the training has progressed to the same point and all other conditions are identical—should be roughly the same. However, I found that the initial reward values ​​were completely different each time, so I investigated the cause. I had been using a modified version of the `collate_fn` from the textbook *Image Recognition with Python*, which contained the following line:

```python
caption = tokenizer.encode(random.choice(cap))
```

In the MS-COCO image captioning dataset, there are five candidate captions for each image. Previously, the `collate_function` was selecting one of these at random, which caused the reward value to vary significantly from one trial to the next. Consequently, I initially implemented the following:

```python
caption = tokenizer.encode(cap[0])
```

However, since both CIDEr and ROUGE-L allow for multiple target captions to be specified for evaluation, I modified the `collate_function` so that it returns all five captions from the `val_loader`.

## Main Topic

Tokenizer is Bert's English tokenizer.

```python
#device = torch.device( "cuda:0" )
model_checkpoint = "google-bert/bert-large-uncased"
tokenizer = BertTokenizer.from_pretrained(model_checkpoint, model_max_length=512)

pad_token_id = tokenizer.pad_token_id
cls_token_id = tokenizer.cls_token_id
sep_token_id = tokenizer.sep_token_id
mask_token_id = tokenizer.mask_token_id
## 2. Register a new special token
special_tokens_dict = {'additional_special_tokens': ['[unused0]']}
num_added_toks = tokenizer.add_special_tokens(special_tokens_dict)
special_tokens_dict = {'additional_special_tokens': ['[unused1]']}
num_added_toks = tokenizer.add_special_tokens(special_tokens_dict)
sos_token_id = tokenizer.encode( "[unused0]" )[1]
print( "sos_token_id:", sos_token_id )
eos_token_id = tokenizer.encode( "[unused1]" )[1]
print( "eos_token_id:", eos_token_id )
````

Sos_token and eos_token are registered.

Next, let’s look at the `collate` function. In this reinforcement learning program, I use two different image sizes—336 and 224—so I create `imgs1` and `imgs2`.

```python
def collate_func(batch: Sequence[Tuple[Union[torch.Tensor, str]]],
                 tokenizer, eos_token_id, pad_token_id, length_max):
    imgs, captions1 = zip(*batch)

    imgs1 = []
    imgs2 = []
    captions2 = []
    for (cap, img ) in zip( captions1, imgs ) :
        imgs1.append( transforms3(img) )
        imgs2.append( transforms2(img) )   
        
        encoded = tokenizer(
           cap,
           padding=False,         
           truncation=True,       
           max_length=length_max, 
           #return_tensors="pt"   
        )
        captions0 = encoded["input_ids"]
        captions = []
        for caption in captions0:
            caption.append( eos_token_id )
            caption.append( eos_token_id )
            captions.append( caption )
        captions2.append( captions )

    imgs1 = torch.stack(imgs1)
    imgs2 = torch.stack(imgs2)

    captions3 = captions2
    captions2 = [list(x) for x in zip(*captions3)]

    targets2 = torch.zeros( 5, len(captions2[0]), length_max, dtype=torch.int )
    lengths2 = []
    for j, captions in enumerate( captions2 ):
    	lengths = [ len( cap ) for cap in captions]
    	lengths2.append( lengths )
    	targets = torch.full((len(captions), length_max),
                         pad_token_id, dtype=torch.int64)
    	for i, cap in enumerate(captions):
            end = lengths[i]
            targets[i, :end] = torch.tensor( cap[:end] )
    	targets2[j] = targets
    
    lengths2 = torch.tensor( lengths2 )
    lengths2 = lengths2.transpose( 0, 1 )
    targets2 = targets2.transpose( 0, 1 )

    return imgs1, imgs2, targets2, lengths2

```

Tramsforms are

```python
from torchvision.transforms import v2

transforms2 = v2.Compose([
    v2.Resize((224, 224)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
])

transforms3 = v2.Compose([
    v2.Resize((336, 336)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    # Clip Model の config から引用。
    v2.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
])
```

Dataloader is

```python
batch_size = 8
num_workers = 4
length_max = 97

val_dataset = dataset.CocoCaptions(root="COCO image file directory",
                                     annFile="COCO anotation file")


collate_func_lambda2 = lambda x: collate_func(x, tokenizer, eos_token_id, pad_token_id, length_max = length_max )
val_loader = torch.utils.data.DataLoader(
                    val_dataset,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    #num_workers=0,
                    pin_memory=False,
                    collate_fn=collate_func_lambda2,
)
```

In practice, `val_dataset` should be a portion of the entire dataset.
With this, you should be able to use `val_loader`.

```python
for n_batch, (imgs, imgs2, captions, caption_lengths) in enumerate( val_loader ):

    
    imgs = imgs.to(device)
    imgs2 = imgs2.to(device)
    captions = captions.to(device)
        
    with torch.no_grad():
        model.eval()
        #model calculation
        # calculation of cider reward
        # calculation of rougeL reward
        
        
        print("cider" )
        print( cider_score )
    
        print( "rougeL" )
        print( rouge_score )
    
```

Assuming `preds` represents the inference tokens (bsz, seq_len) and `targets` represents the ground-truth caption tokens (bsz, 5, seq_len), CIDEr and ROUGE-L can be calculated as follows:

```python
targets5 =  targets.clone().to(self.device)

bsz, num_refs, seq_len = targets5.shape

preds1 = preds.clone().to(self.device )
decoded = self.tokenizer.batch_decode(preds1, skip_special_tokens=False)
preds_str = [s.replace("[PAD]", "").strip() for s in decoded]

decoded_targets = self.tokenizer.batch_decode(
    targets5.reshape(-1, seq_len), skip_special_tokens=False
)
flat_targets_str = [s.replace("[PAD]", "").strip() for s in decoded_targets]

targets_str_list = [
    flat_targets_str[i * num_refs : (i + 1) * num_refs] for i in range(bsz)
]

# compute reward metric
seq_len = preds.shape[1]

pred_dict = {str(i): [item] for i, item in enumerate(preds_str)}
target_dict = {str(i): items for i, items in enumerate(targets_str_list)}

score, scores = self.scorer.compute_score(target_dict, pred_dict)
reward_cider = torch.tensor( scores ).to( self.device )[:,None]

reward_rouge = [
    [max(self.rougeL.score(t, pred)['rougeL'].fmeasure for t in targets_5)]
    for pred, targets_5 in zip(preds_str, targets_str_list)
]
reward_rouge = torch.tensor(reward_rouge, dtype=torch.float32, device=self.device)

```


While it worked with `num_workers > 0` during the testing phase, the program would stall midway when integrated into the actual reinforcement learning pipeline—unless `num_workers` was set to 0.
