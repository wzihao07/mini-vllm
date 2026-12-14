'''对应真实文件：vllm/v1/core/kv_cache_manager.py（:35/:131 起）'''
"""KVCacheBlocks（分配结果的载体）＋ KVCacheManager（发块窗口）。"""


class KVCacheBlocks:
    """分配结果：一个请求在各组拿到的块（:35 真实 docstring 原话：
    "work as the interface between scheduler-side and worker-side"）。
    支持相加（__add__）——前缀命中的块＋新分配的块拼成全量。"""

    def __add__(self, other: "KVCacheBlocks") -> "KVCacheBlocks":
        '''两组块拼接（请求续长时：已有块＋新块）'''
        ...

    def get_block_ids(self, group_id: int = 0) -> tuple[int, ...]:
        '''取某组的块号（:66 起，三个重载：按组/全组/去哈希）'''
        ...


class KVCacheManager:
    def __init__(self, kv_cache_config):
        ''':167 造 KVCacheCoordinator（协调各族 single_type manager）；
        HiSparse 的驻留管家由它延迟创建（connector.bind 时注入）'''
        '''点 KVCacheCoordinator 跳 → vllm/v1/core/kv_cache_coordinator.py'''
        from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator

        self.coordinator = KVCacheCoordinator(kv_cache_config)
        ''':379 coordinator.single_type_managers——各族 manager 列表'''

    def new_step_starts(self):
        '''步首复位（Scheduler.schedule 开头调）'''
        ...

    def get_computed_blocks(self, request) -> KVCacheBlocks:
        '''前缀命中查询（:288）：门面——真实 :272/:326 转发给调度台'''
        return self.coordinator.find_longest_cache_hit(request)

    def get_computed_blocks_for_connector(self, request) -> KVCacheBlocks:
        '''给连接器看的命中块（:352）：连接器经此取自己的账（scheduler:686 调）'''
        return self.coordinator.find_longest_cache_hit(request)

    def allocate_slots(self, request, num_new_tokens, num_new_computed_tokens=0, new_computed_blocks=None, num_lookahead_tokens=0, num_external_computed_tokens=0, delay_cache_blocks=False, num_encoder_tokens=0) -> KVCacheBlocks:
        '''发块主入口（:401，签名摘自真实）：对每族问 manager"要几块"
        ——热区的 wholesale 分配、驻留页的按需分配都在这一问里发生'''
        ...

    def free(self, request: Request) -> None:
        '''请求结束归还全部块（:650）'''
        ...

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        '''连接器要求的延迟释放：先弹出不还（:681，HiSparse 的
        host 镜像完成前页不回池）。真实转发调度台 :414'''
        return self.coordinator.pop_blocks_for_free(request.request_id)

    def free(self, request: Request) -> None:
        '''结束归还（:650）：转发调度台 :404——块回 BlockPool'''
        self.coordinator.free(request.request_id)
