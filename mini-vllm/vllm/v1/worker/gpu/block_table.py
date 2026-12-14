'''对应真实文件：vllm/v1/worker/gpu/block_table.py'''
"""BlockTables：每步把"请求→块号"收集成前向直接读的表组。

全系统最重要的一张表就在这里：input_block_tables。它的写入约定
（只写 [0, num_blocks)）是 HiSparse 胶水"清洗"故事的源头。
"""


class BlockTables:
    def __init__(self, num_kv_cache_groups, max_num_reqs, max_num_blocks, device):
        '''
        :85-87 每组一张持久表：行=batch 座位，列=该请求第几块，格子=块号
        初始全 0（null）——注意：null 是 0，不是 -1（-1 是 v2 融合内核的私有约定）
        '''
        self.input_block_tables = [
            zeros((max_num_reqs, max_num_blocks)) for _ in range(num_kv_cache_groups)
        ]
        '''
        计数表：num_blocks[组][请求] = 该请求在该组当前持有的块数
        （由 append_block_ids 随调度器下发的块 id 累加，kernel 每步读它决定拷几列）
        '''
        self.num_blocks = zeros((num_kv_cache_groups, max_num_reqs))
        self._num_dirty_rows = 0

    def gather_block_tables(self, idx_mapping, num_reqs_padded):
        """每步的收集：内部持久登记（按请求索引）→ input_block_tables（按 batch 行）。

        batch 每步重排，所以每步按 idx_mapping（batch 行→请求号）重新收集一遍。

        kernel 对每个（组，batch 行）做三件事：
          读 num_blocks = self.num_blocks[组][req_idx]          （:307）
          只拷前 num_blocks 列：
            dest_row[offset] = src_row[offset]  for offset in [0, num_blocks)
            （:323-330——只写 [0, num_blocks)！后面的列不动）
        于是：
          · 有热区的请求（num_blocks=6 全宽）→ 整行真块号
          · 没热区的请求（num_blocks=0）→ 一格都不写 → 躺着上一任的旧块号（残留）
        补齐行（batch_idx >= num_reqs）整行清 0（:298-303）
        """
        return tuple(bt[:num_reqs_padded] for bt in self.input_block_tables)
