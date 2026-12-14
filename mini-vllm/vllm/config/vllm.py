'''对应真实文件：vllm/config/vllm.py（VllmConfig 与子配置合述；真实仓里各子配置在独立文件）'''
"""配置装配中心：EngineArgs 的原始字段在这里校验、派生、打包成 VllmConfig。

三个要点（"配置三态"）：
①脚本显式写的 ②字段默认值 ③__post_init__ 跨子配置派生——用户没写的东西很多在这一步补齐。
"""

from dataclasses import dataclass, field


@dataclass
class SchedulerConfig:
    '''调度器的两个硬顶：max_num_seqs＝并发请求数上限（不是 token！）'''
    max_num_seqs: int = 1024
    '''max_num_batched_tokens＝单步 token 预算（MTP 时每请求每步吃 spec+1 个）'''
    max_num_batched_tokens: int = 8192


@dataclass
class HiSparseConfig:
    '''
    真实位置：vllm/config/attention.py:21-32。全部字段只有两个——设计原则：
    配置只放"用户能调且推导不出来"的东西，其余几何全部派生
    '''
    '''每请求热区行数；None→自动 (q_len+1)×topk'''
    device_buffer_size: int | None = None
    '''prefill 期是否急切镜像到 host'''
    eager_host_mirror: bool = True


@dataclass
class AttentionConfig:
    backend: str | None = None
    '''HiSparse 旋钮挂在 attention 下'''
    hisparse_config: HiSparseConfig | None = None


@dataclass
class VllmConfig:
    scheduler_config: SchedulerConfig = field(default_factory=SchedulerConfig)
    attention_config: AttentionConfig = field(default_factory=AttentionConfig)

    def __post_init__(self):
        '''
        :1449 跨子配置派生的总入口：校验互相矛盾的组合、补默认值
        :1806-1810 hisparse 自动配置：引擎看到 HiSparseConnector 而用户没写旋钮时，
        补一个零参 HiSparseConfig()（device_buffer_size=None→运行时自动解析）
        '''
        if self._uses_hisparse_connector() and self.attention_config.hisparse_config is None:
            self.attention_config.hisparse_config = HiSparseConfig()

    @classmethod
    def from_engine_args(cls, args) -> "VllmConfig":
        '''EngineArgs（CLI flags 的 dataclass 形态）→ 打包 → __post_init__ 派生'''
        cfg = cls(scheduler_config=SchedulerConfig(max_num_seqs=args.max_num_seqs))
        return cfg

    def _uses_hisparse_connector(self) -> bool:
        '''简化：本仓恒走 HiSparse 路线'''
        return True
