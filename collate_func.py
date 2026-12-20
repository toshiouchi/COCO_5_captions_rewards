transforms2 = v2.Compose([
    v2.Resize((224, 224)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    #v2.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
])

# 画像のtransformsを定義
transforms3 = v2.Compose([
    v2.Resize((336, 336)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    ## Coco データセット 2017 train の平均と標準偏差
    #v2.Normalize((0.456,0.427,0.401),(0.224,0.219,0.231) )
    # ImageNetデータセットの平均と標準偏差
    #v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    # Clip Model の config から引用。
    v2.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
])

def collate_func(batch: Sequence[Tuple[Union[torch.Tensor, str]]],
                 tokenizer, eos_token_id, pad_token_id, length_max):
    imgs, captions1 = zip(*batch)

    #print( "1" )
    imgs1 = []
    imgs2 = []
    captions2 = []
    for (cap, img ) in zip( captions1, imgs ) :
        imgs1.append( transforms3(img) )
        imgs2.append( transforms2(img) )   
        #caption = tokenizer.encode(random.choice(cap))
        #captions0 = [ tokenizer.encode(ca) for ca in cap ]
        ## バッチでエンコード（PyTorchテンソルで出力）
        encoded = tokenizer(
           cap,
           padding=False,          # バッチ内の最大長に合わせてパディング
           truncation=True,       # モデルの最大長（512など）を超えたら切り捨て
           max_length=length_max,        # 必要に応じて最大長を指定
           #return_tensors="pt"    # 'pt' で PyTorch の Tensor として返す
        )
        captions0 = encoded["input_ids"]
        #print( "captions0:", captions0 )
        captions = []
        for caption in captions0:
            caption.append( eos_token_id )
            caption.append( eos_token_id )
            captions.append( caption )
        captions2.append( captions )

    #print( "2" )

    # キャプションの長さが降順になるように並び替え
    imgs1 = torch.stack(imgs1)
    imgs2 = torch.stack(imgs2)

    captions3 = captions2
    #captions2 = captions2.transpose( 0, 1 )
    captions2 = [list(x) for x in zip(*captions3)]

    #print( "3" )
    targets2 = torch.zeros( 5, len(captions2[0]), length_max, dtype=torch.int )
    #targets2 = []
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

    #print( "4" )
    
    return imgs1, imgs2, targets2, lengths2

