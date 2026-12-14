'''对应真实文件：vllm_ascend/attention/sfa_hisparse.py（融合算子胶水之前的原始形态，:212 起）'''
"""AscendHiSparseImpl：HiSparse 的 Ascend 注意力实现（resolver 路径）。

真实类清单：AscendHiSparseImpl:212（继承 AscendSFAImpl）＋
AscendHiSparseMetadata:129 / AscendHiSparseMetadataBuilder:137 /
AscendHiSparsePrefillStagingPlan:99（Core 暂存计划的 Ascend 修正版）。

decode 一步的读路径在这里闭环：
indexer 选 top-k → _execute_sparse_flash_attention_process →
cache.swap_in（三级查找＋搬入热区）→ 打包行 → 稀疏 attention。
"""

_ATTENTION_CHUNK_ROWS = 32  # 每次注意力打包的行数上限


class AscendHiSparseImpl(AscendSFAImpl):
    def __init__(self):
        '''本层的 HiSparseCacheHandle（门面）'''
        self.hisparse_cache = ...
        '''模型侧索引组（HiSparseMLAIndexGroup）＋本层在组里的编号'''
        self.index_group = ...
        self.index_group_index = ...
        self.kv_lora_rank = 512
        self.qk_rope_head_dim = 64

    def forward(self, layer_name, hidden_states, kv_cache, attn_metadata, output=None):
        '''每层前向（真实 :484 起）三段：
        ①工作区（C8/PCP 各自的预分配）
        ②组开跑准备：prepare_for_batch（每个干活者 begin_forward：
          _swap_step 归零；只有组主的第 0 层触发）＋ PCP 查询准备
        ③KV 写路径（exec_kv：本层新 token 的 KV 写进驻留尾页）＋读路径'''
        self.index_group.prepare_for_batch(self.index_group_index, attn_metadata)
        '''真实 :309/:798：记录 top-k 就绪事件，拷贝流上的换入等它'''
        self.index_group.set_logical_topk_ready(self.index_group_index)
        if self.index_group_index == 0:
            prepare_pcp_query_states(self.hisparse_cache, attn_metadata)
        hidden_states, ql_nope, q_pe, kv = self.exec_kv(kv_no_split, cos, sin, kv_cache, slots, attn_metadata)
        '''真实 :514：exec_kv 后走父类 forward（注意力段）'''
        return super().forward(layer_name, hidden_states, kv_cache, attn_metadata, output)

    def exec_kv(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata, *, defer_wait=False):
        ''':512 KV 写路径：RMSNorm＋RoPE 后写进驻留尾页；host 镜像按策略提交'''
        ...

    def _execute_sparse_flash_attention_process(self, ql_nope, q_pe, kv_cache, topk_indices, attn_metadata, actual_seq_lengths_query, actual_seq_lengths_key, block_table=None):
        '''decode 读路径的心脏（真实 :778 起）。'''
        cache = self.hisparse_cache
        num_decode = attn_metadata.num_decode_tokens
        '''★ 换入：三级查找在这里发生（驻留直读/热区命中/host DMA 进热区），
        返回 physical（每个选中 token 的物理行址）。逻辑→物理一步完成'''
        '''→ vllm/v1/hisparse/runtime.py :: HiSparseCacheHandle.swap_in
        （内部三级查找 → vllm_ascend/hisparse/cache_ops.py :: hisparse_resolve_residency）'''
        physical = cache.swap_in(
            attn_metadata.req_id_per_token[:num_decode],
            block_table=cache.source_block_table,
            logical_topk_indices=topk_indices[:num_decode],
            block_size=attn_metadata.block_size,
            num_valid_rows=attn_metadata.query_start_loc[-1:],
        )
        '''打包选中的行进连续工作区 → 稀疏 attention 读工作区'''
        return self._attention_physical(
            ql_nope[:num_decode],
            q_pe[:num_decode] if q_pe is not None else None,
            self.index_group.physical_kv_cache(self.index_group_index),
            physical,
        )

    def _execute_sparse_flash_attention_process(self, ql_nope, q_pe, kv_cache, topk_indices, attn_metadata, actual_seq_lengths_query, actual_seq_lengths_key, block_table=None):
        '''decode 读路径的心脏（真实 :778 起）——attention 链的最后一段'''
        ...

    def _attention_physical(self, query, query_rope, packed_cache, physical_topk):
        ''':651 分块（_ATTENTION_CHUNK_ROWS）打包：pack_attention_rows 把
        physical 指的行拷进 latent/rope 工作区（-1 无效行排尾保序），
        npu_sparse_flash_attention 按工作区算注意力'''
        '''→ vllm_ascend/hisparse/cache_ops.py :: pack_attention_rows'''
        from vllm_ascend.hisparse.cache_ops import pack_attention_rows

        for start in range(0, query.shape[0], _ATTENTION_CHUNK_ROWS):
            physical = physical_topk[start : start + _ATTENTION_CHUNK_ROWS]
            pack_attention_rows(packed_cache, physical, latent, rope, self.kv_lora_rank)
            outputs.append(torch.ops._C_ascend.npu_sparse_flash_attention(...))
        return cat(outputs)
