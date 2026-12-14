'''对应真实文件：vllm/v1/core/single_type_kv_cache_manager.py（节选）'''
"""每"族"缓存一个 manager（真实 3500+ 行 13 个 manager，此处只留
HiSparse 相关的四个＋基类）。

真实类清单（行号）：SingleTypeKVCacheManager(ABC):50 /
FullAttentionManager:744 / ...（RSWA/SlidingWindow/Mamba 等略）/
HiSparseSourceManager:2228 / _HiSparseAuxiliaryManager:2382 /
HiSparseHotManager:2413 / HiSparseResidentManager:2498
"""


class SingleTypeKVCacheManager(ABC):
    """族基类：按 token 需要逐块分配（序列长到哪，块发到哪）。"""

    def get_num_blocks_to_allocate(self, request_id, num_tokens) -> int: ...
    def allocate_new_blocks(self, request_id: str, num_tokens: int) -> list: ...
    def find_longest_cache_hit(self, request) -> tuple: ...


class FullAttentionManager(SingleTypeKVCacheManager):
    """全注意力族：普通分页＋前缀哈希缓存（块哈希在这里）"""


class HiSparseSourceManager(FullAttentionManager):
    """Host-tier manager with a private pool; publishes hashes once durable.
    （真实 docstring 原话）

    每页都有 host 块：host 池不够就分配失败——保证每个 NPU 驻留页
    都能写回并回收。前缀哈希由它持有（source 池是 host 命中的账本）；
    coordinator（驻留管家）由它挂载。
    """

    '''★ 唯一显式声明 .coordinator 的位置（stmgr.py:2235）：
    驻留管家构造时回挂（coordinator.py:148 manager.coordinator = self），
    并对本组调 bind_host_pool 绑 host 池容量'''
    coordinator: "HiSparseCoordinator | None" = None
    '''host 层保留设备各族已经丢掉的前缀（retains_longer_hit）'''
    retains_longer_hit = True


class _HiSparseAuxiliaryManager(SingleTypeKVCacheManager):
    """HiSparse 的"临时族"基类：前缀哈希归 source 池管，这些族不缓存。
    .coordinator 属性不在类上声明——由驻留管家构造时动态回挂
    （coordinator.py:131-132 manager.coordinator = self），供分配/缓存
    钩子反向找管家用。"""

    def cache_blocks(self, request, num_tokens, **kwargs):
        '''真实由调度台 cache_blocks(:358/:376) 逐族调——临时族覆写为不缓存'''
        return None

    @classmethod
    def find_longest_cache_hit(cls, *args, **kwargs):
        '''永远不自己命中（host 命中走 HiSparseSourceManager）'''
        return tuple([]), 0


class HiSparseHotManager(_HiSparseAuxiliaryManager):
    """热区族：整块一次性分配（wholesale:2486-2491）——'一步决策'哲学。"""

    def __init__(self, kv_cache_spec, **kwargs):
        super().__init__(kv_cache_spec, **kwargs)
        '''blocks_per_request ＝ cdiv(device_buffer_size, 128)：每请求热区块数（恒定）'''
        self.blocks_per_request = kv_cache_spec.blocks_per_request
        '''驻留管家置位："这个请求该拿热区了"'''
        self.hot_required: set = set()

    def require_hot(self, request_id: str):
        self.hot_required.add(request_id)

    def has_hot(self, request_id: str) -> bool:
        return len(self.req_to_blocks.get(request_id, ())) == self.blocks_per_request

    def get_num_blocks_to_allocate(self, request_id, num_tokens) -> int:
        '''需要热区的三种情形：外部导入 / 新请求接 host 前缀 / 被要求切换'''
        if request_id in self.hot_required:
            return self.get_num_required_blocks(request_id)
        return 0

    def allocate_new_blocks(self, request_id: str, num_tokens: int) -> list:
        if request_id not in self.hot_required:
            return []
        ''':2486-2491 wholesale：一次拿满 blocks_per_request 块。
        没被准入的请求一块不给（gather kernel 对它一行都不写→残留的来源）'''
        new_blocks = self.block_pool.get_new_blocks(self.blocks_per_request)
        self.req_to_blocks[request_id].extend(new_blocks)
        return new_blocks


class HiSparseResidentManager(_HiSparseAuxiliaryManager):
    """驻留页族：跟随调度正常逐块分配（decode 尾页、prefill 新页）"""
