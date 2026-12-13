# Building3D++

**An Urban-Scale Dataset for Semantic Reconstruction of Fine-Grained Building Models from Point Clouds**

[Project page](https://yjlcv.github.io/Building3D-Plus-Plus/) · [Evaluation instructions](evaluation/README.md)

The [evaluation code](evaluation/) compares predicted and ground-truth building meshes for LoD3.0 and LoD3.3.

To download just the evaluator:

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/YJLCV/Building3D-Plus-Plus.git
cd Building3D-Plus-Plus
git sparse-checkout set evaluation
cd evaluation
```

Follow the [setup, input format and run instructions](evaluation/README.md).
