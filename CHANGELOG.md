# CHANGELOG

<!-- version list -->

## v0.3.0 (2026-11-29)


## v0.3.0-rc.1 (2026-11-29)

### Bug Fixes

- **infra**: Forward query strings through CloudFront
  ([`02b74fd`](https://github.com/sachahu1/diffusion-streaming-api/commit/02b74fd99f4f4e6a9e1871b2600180371d156269))

### Build System

- Ship the conditional model files
  ([`93cae60`](https://github.com/sachahu1/diffusion-streaming-api/commit/93cae608ce5d71bcd49a4cb237d485cc02c91a57))

- **deps**: Require diffusion-model-framework 1.2.0
  ([`8a5e558`](https://github.com/sachahu1/diffusion-streaming-api/commit/8a5e558742fed2ef570c015fdc99715b81a22d7b))

### Chores

- Trim verbose comments
  ([`41d31b6`](https://github.com/sachahu1/diffusion-streaming-api/commit/41d31b6e8af16cdf0a6e26e87f30d219cc4cf458))

### Features

- Add a conditional latent diffusion route
  ([`19d2076`](https://github.com/sachahu1/diffusion-streaming-api/commit/19d2076bdb6177b66f9f5ee915aa418b5213ec3e))

- Export and run conditional UNets
  ([`4054d90`](https://github.com/sachahu1/diffusion-streaming-api/commit/4054d902c4f651ecee73eebf640bb5834e3ea35c))

- **scripts**: Resolve autoencoder configs when trimming
  ([`c6eb79e`](https://github.com/sachahu1/diffusion-streaming-api/commit/c6eb79e3516b9c3218ed345394306fe9b974fa5b))

### Performance Improvements

- Size the ONNX thread pool from the Lambda memory
  ([`945ef2b`](https://github.com/sachahu1/diffusion-streaming-api/commit/945ef2b8ec726416a43866ee5c2a553ce1e3c93b))

### Refactoring

- Share latent model loading and sampling
  ([`1e5cfd5`](https://github.com/sachahu1/diffusion-streaming-api/commit/1e5cfd5222a2b2f2939f26999a75d0903b002869))


## v0.2.0 (2026-11-25)


## v0.2.0-rc.1 (2026-11-25)

### Build System

- Ship the latent model files in the image
  ([`630d970`](https://github.com/sachahu1/diffusion-streaming-api/commit/630d970d90f629f607948a9ef839d91a75980f6d))

- **deps**: Bump the framework to 1.2.0rc2 and add onnxruntime
  ([`053dc14`](https://github.com/sachahu1/diffusion-streaming-api/commit/053dc148de4465b59b05a8884655dd422f4a643e))

### Features

- Add a latent diffusion route
  ([`1321fca`](https://github.com/sachahu1/diffusion-streaming-api/commit/1321fca6fb2a3807c0e1a6a6bbdc232016bfae0b))

- **scripts**: Add checkpoint trimming and ONNX export
  ([`da506a5`](https://github.com/sachahu1/diffusion-streaming-api/commit/da506a5142df1a986f6bf2faacda198b71b034af))


## v0.1.0 (2026-11-18)


## v0.1.0-rc.3 (2026-11-18)

### Bug Fixes

- **docker**: Use uppercase AS in multi-stage FROM lines
  ([`d3ce9e8`](https://github.com/sachahu1/diffusion-streaming-api/commit/d3ce9e865e45d12f50a0e92f96564d27bfbea2a3))

### Continuous Integration

- Refresh uv.lock as a semantic-release asset
  ([`f2216f4`](https://github.com/sachahu1/diffusion-streaming-api/commit/f2216f4329e45355fb9a8faf253dbe5ba8c51547))

- Run semantic-release on the runner so uv is available
  ([`3b90137`](https://github.com/sachahu1/diffusion-streaming-api/commit/3b90137b5167b93538aa3e0d2998969b62c767d4))

- Shorten comments
  ([`cc6de9e`](https://github.com/sachahu1/diffusion-streaming-api/commit/cc6de9ec49e0aa010f26dedfa92d091e2c8cf27d))

- Simplify release build command to uv lock
  ([`1c394e7`](https://github.com/sachahu1/diffusion-streaming-api/commit/1c394e7a661977eaf9cdb062f9f8750cb89ed611))


## v0.1.0-rc.2 (2026-11-18)

### Build System

- Migrate from poetry to uv
  ([`45a0ce8`](https://github.com/sachahu1/diffusion-streaming-api/commit/45a0ce8a05bb9d68e1b667ff627acf4f60cd48f7))

### Chores

- Untrack sam build artifacts
  ([`37e6a0d`](https://github.com/sachahu1/diffusion-streaming-api/commit/37e6a0ddbf1927d72ce49ec24c78d38a0661f0b8))

- **infra**: Drop local aws profile from samconfig
  ([`d645f81`](https://github.com/sachahu1/diffusion-streaming-api/commit/d645f8125dc3efab6fccb458b83a84211d9c10c0))

### Continuous Integration

- Bump test workflow actions to node 24 releases
  ([`0bc1eb1`](https://github.com/sachahu1/diffusion-streaming-api/commit/0bc1eb11e172bbe1304c4990c12770b8997a10c4))

- Call docs workflow directly from release workflow
  ([`86015c7`](https://github.com/sachahu1/diffusion-streaming-api/commit/86015c7ce4a2e0e32526707ad3d62dca0a107e63))

- Push image to ECR and update lambda on release
  ([`28133d3`](https://github.com/sachahu1/diffusion-streaming-api/commit/28133d33e57a0e9224dea8a70e3fe5939beac25e))

### Features

- Build model from checkpoint config and use EMA weights
  ([`d71b93e`](https://github.com/sachahu1/diffusion-streaming-api/commit/d71b93ef4e4df239c540400912625620f5f4d15f))

### Performance Improvements

- Load model once per container and add warm-up endpoint
  ([`48b9bb7`](https://github.com/sachahu1/diffusion-streaming-api/commit/48b9bb7e151ac1f5483ad00a0326f032222f9aa5))


## v0.1.0-rc.1 (2026-11-08)

- Initial Release
