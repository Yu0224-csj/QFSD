# Data format

## MMSA pickle

The loader accepts the common processed pickle structure used by MMSA-derived repositories.

```python
payload = {
  "train": split_dict,
  "valid": split_dict,  # `val` and `dev` are also accepted
  "test": split_dict,
}
```

A split dictionary requires:

```python
text_bert: [N, 3, T]      # optional; preferred when using BERT token mode
# or
text: [N, T, D_text]
audio: [N, T_audio, D_audio]
vision: [N, T_vision, D_vision]
regression_labels: [N] or [N,1]
```

Optional fields:

```python
id / ids
raw_text
text_lengths
audio_lengths
vision_lengths
```

Rows containing only zeros are interpreted as padding if lengths are absent. NaN and infinite values are converted to zero.

## Text modes

### `bert_tokens`

`text_bert[:,0,:]` is interpreted as input IDs, `[:,1,:]` as attention mask, and `[:,2,:]` as token-type IDs. Install the `bert` optional dependency and make the pretrained model available locally or through Hugging Face.

### `features`

`text` is treated as a pre-extracted float tensor `[N,T,D]`. This mode is used by the synthetic test and can be used with cached BERT/RoBERTa features.

## Dataset licensing

MOSI/MOSEI media and processed features are not redistributed. Follow the CMU Multimodal SDK and the dataset providers' terms.
