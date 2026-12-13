# Building3D++

**An Urban-Scale Dataset for Semantic Reconstruction of Fine-Grained Building Models from Point Clouds**

Ruisheng Wang · Yujun Liu (corresponding author) · Kuihao Wang · Shangfeng Huang · Kun Zhou · Hongsheng Zhang

[Project page](https://yjlcv.github.io/Building3D-Plus-Plus/) · [Interactive examples](https://yjlcv.github.io/Building3D-Plus-Plus/#explore) · [Evaluation code](evaluation/) · [Dataset (access required)](https://huggingface.co/datasets/SZU-SIC/Building3D-Plus-Plus)

Building3D++ pairs airborne and mobile laser scans of 50,000 buildings in Hong Kong with annotated wireframes and semantic meshes.

## Evaluation

The [reconstruction evaluator](evaluation/) measures geometry and projected-point semantic quality for LoD3.0 and LoD3.3. It includes a synthetic example you can run without dataset access. This is the December 2026 leaderboard protocol, not the triangle-level segmentation protocol.

To fetch the evaluator without downloading the project videos or viewer assets:

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/YJLCV/Building3D-Plus-Plus.git
cd Building3D-Plus-Plus
git sparse-checkout set evaluation
cd evaluation
```

See the [setup and quick start](evaluation/README.md#quick-start) for the CUDA requirements, input formats and metric definitions.
