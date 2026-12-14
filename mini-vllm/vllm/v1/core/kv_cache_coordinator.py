'''对应真实文件：vllm/v1/core/kv_cache_coordinator.py'''
"""KVCacheCoordinator：发块的协调者——按层路由到各族 single_type manager，
并延迟创建 HiSparse 的驻留管家。

Scheduler 不直接碰各族 manager，都经它。真实实现还处理层→组的映射、
混合模型的组路由、命中率统计。
"""

from vllm.v1.core.single_type_kv_cache_manager import HiSparseHotManager


class KVCacheCoordinator:
    def __init__(self, kv_cache_config):
        '''各族 manager 列表（真实由 kv_cache_config 的分组造出：
        FullAttentionManager / HiSparseSourceManager / HiSparseHotManager /
        HiSparseResidentManager ...）'''
        self.single_type_managers: list = []
        '''真实还有：self.block_pool（调度台自造的块池）、eagle_group_ids 等。
        注意：驻留管家不挂这里——见文件尾注释'''
        self.block_pool = BlockPool(...)

    def allocate_new_blocks(self, request) -> list:
        '''发块：对每族问 get_num_blocks_to_allocate → allocate_new_blocks。
        热区的 wholesale 分配（HiSparseHotManager）就在这一问里发生'''
        for manager in self.single_type_managers:
            ''':243/:253 先逐族问要几块'''
            n = manager.get_num_blocks_to_allocate(request.request_id, num_tokens)
            ''':340 再让各族实际出块（族内转 BlockPool）'''
            manager.allocate_new_blocks(request.request_id, num_tokens)
        return []

    def free(self, request_id: str) -> None:
        '''真实 :404：结束归还——块还回 BlockPool（free_blocks）'''
        self.block_pool.free_blocks(blocks)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        '''真实 :414：延迟释放——先弹出暂不还池（HiSparse 镜像完成前）'''
        ...

    def find_longest_cache_hit(self, request) -> tuple:
        '''前缀命中（:464/:519）：按族问——HiSparse 的 host 命中由
        HiSparseSourceManager 答出（持块哈希），Hot/Resident 恒不命中'''
        for manager in self.single_type_managers:
            blocks, num_computed_tokens = manager.find_longest_cache_hit(request)
        return blocks, num_computed_tokens


# 驻留管家（HiSparseCoordinator）不挂在 KVCacheCoordinator 上：
# 真实由 vllm/v1/hisparse/coordinator.py :: get_hisparse_coordinator(:940) 构造——
# 先扫各族 manager 的 .coordinator 属性找已有的（记忆化），没有才新建。
# 构造时管家持有全部三类 manager（hot_managers/resident_managers/host_manager），
# 并把自己回挂到三类 manager 的 .coordinator 上（coordinator.py:131-132/:148）；
# 其中 HiSparseSourceManager 是正主：显式声明该属性（stmgr.py:2235）、全局唯一
# （"Only one HiSparse host group"）、被绑 host 池（bind_host_pool）。
# 触发点：connector.bind_kv_cache_manager（kvconnector.py:274-281）。
