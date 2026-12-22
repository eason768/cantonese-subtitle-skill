# 模型选择参考

下列体积是具体权重文件的近似磁盘大小，运行内存、下载依赖和耗时另算。模型速度与准确率需用用户设备和素材实测。现有工作台使用 Apple Silicon 的 MLX 路径，其他平台需要额外适配。

| 顺序 | 模型 | 体积参考 | 粤语识别表现与取舍 | 当前工作台 |
|---|---|---|---|---|
| 1 | Qwen3-ASR-1.7B MLX 4-bit + Qwen3-ForcedAligner-0.6B | 参考权重约 1.5 GiB + 1.7 GiB；运行内存尚未实测 | 千问支持香港粤语口音；配套对齐返回字词时间。需要两个模型，当前接口不返回逐词置信度。该参考单段测试字错较少，但存在明显断句和时间异常。 | 已接入；默认无提示词 |
| 2 | Alvanlii Whisper Small Cantonese 的 MLX 版本 | 参考权重约 459 MiB；运行内存尚未实测；另有 GGML 文件约 465 MiB，可只安装需要的格式 | 粤语微调，适合交叉重听；此前单段较快但有漏句。音质和素材变化会影响结果。 | 已接入；无提示词 |
| 3 | Whisper large-v3-turbo Q4 MLX | 参考权重约 442 MiB；运行内存尚未实测 | 支持参考文字对齐；多语言模型，粤语对白或唱词可能漏识、改写。 | 已接入；工作台使用统一处理配置 |
| 额外候选 | SenseVoiceSmall | 官方 model.pt 约 936 MB；第三方 INT8 ONNX 模型约 239 MB | 官方支持粤语，模型较小；具体速度、粤语对白效果、时间戳能力依运行后端及版本而定。 | 已接入；识别用 SenseVoice，词时间用千问对齐器，置信度为空，热词不支持。 |

一组此前在 Apple 芯片 Mac 上进行的单次参考测试，以一段 71.4 秒对白和对应核对 JSON 为基准，统一繁简并去除标点后，千问字符错误率 25.8%，Alvanlii 38.1%，Whisper turbo 84.5%，越低越好。千问无自定义提示且仅输出文字；Alvanlii 无提示并生成词级时间；turbo 使用工作台口播提示并生成词级时间。参考稿有未完全确定的句子，且配置不同，这组数字只描述该次测试，不能当作通用精度或严格公平排名。另一次音频中千问也出现严重断句与时间问题。SenseVoice 在此音频未测试，不给出虚构精度。

工作台的模型可用于对白或歌曲，但不同模型对歌曲的效果尚未系统比较；歌曲内容需格外回听。

模型并非所有音频都准确。对用户自己的核准音频比较整体错字、漏句、时间和耗时。标明测试条件及模型配置，不把单段结果当普遍排名。

模型来源和许可证须按最终下载的具体版本确认。不要把原版许可证自动套用到第三方转换版。

- Qwen3-ASR 官方：https://huggingface.co/Qwen/Qwen3-ASR-1.7B
- Qwen3 对齐模型：https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B
- 千问 ASR MLX 4-bit：https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-4bit
- Alvanlii 原版：https://huggingface.co/alvanlii/whisper-small-cantonese
- Whisper 原版：https://huggingface.co/openai/whisper-large-v3-turbo
- SenseVoice 官方：https://github.com/QwenAudio/SenseVoice
- SenseVoiceSmall INT8 示例：https://huggingface.co/twmht/sherpa-onnx-sense-voice-small


## 可选探索：Fun-ASR-Nano

Fun-ASR-Nano-2512 官方支持粤语，适合与现有模型做同音频对测。当前工作台和安装脚本未接入此模型，不要把它列为已经可选或承诺安装后能直接导出 SRT。公开资料不足以判断它在本用户素材上比千问更准。

Apple 芯片 Mac 可参考 mlx-audio 的 Fun-ASR-Nano 适配文档和社区 MLX 权重进行独立试验：
- 模型原版：https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512
- MLX 社区版：https://huggingface.co/mlx-community/Fun-ASR-Nano-2512
- 运行和转换文档：https://github.com/Blaizzy/mlx-audio/blob/main/docs/models/stt/fun-asr-nano.md

用户选择尝试时，先核对权重与运行库版本和许可证，在独立环境按文档安装 mlx-audio，下载到用户指定的模型目录（例如 ~/Downloads/粤语字幕工具/models/Fun-ASR-Nano-2512），使用无热词的同一段粤语音频对测模型输出和耗时。上述目录仅是建议位置，不要覆盖已有文件。输出是独立候选，安装完成不等于工作台已支持。

如进一步接入工作台，需实现模型入口、音频分段、繁体和粤拼输出、局部重听及项目元数据；分别验证时间戳和置信度来源。FunASR 的 CTC 时间戳依赖具体版本和权重组件，不能假定所有后端都有可靠时间戳。必要时评估已有的千问强制对齐器，验证粤语时间和置信度语义后再保存。比较文本准确度、漏句、耗时和时间码，再决定是否加入默认选项。
