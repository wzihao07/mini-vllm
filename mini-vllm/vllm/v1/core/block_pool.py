'''对应真实文件：vllm/v1/core/block_pool.py'''
"""BlockPool：所有族的块池。null 块约定是全系统的地基。"""


class BlockPool:
    def __init__(self, num_blocks: int):
        '''块 id 从 0 递增；free_block_queue 是空闲块队列'''
        self.free_block_queue = [Block(i) for i in range(num_blocks)]
        '''
        :164-165 第一个出队的块被指定为 null 块——池子刚建时队首就是 id 0，
        所以全系统约定 null_block == 0（HiSparse 的 dg/residency 都用 0 当"空"）
        '''
        self.null_block = self.free_block_queue.pop(0)
        self.null_block.is_null = True

    def get_new_blocks(self, n: int) -> list:
        return [self.free_block_queue.pop(0) for _ in range(n)]

    def free_blocks(self, blocks: list):
        '''请求结束归还（真实 :831 驻留管家 :252 也直接调）。HiSparse 的
        失效通道会顺带把 dg 里指向这些块的条目清掉'''
        self.free_block_queue.extend(blocks)


# 块类是 KVCacheBlock（定义在 vllm/v1/core/kv_cache_utils.py，本文件导入使用）


# 真实无模块级 get_block_pool：BlockPool 由 KVCacheCoordinator 构造持有
