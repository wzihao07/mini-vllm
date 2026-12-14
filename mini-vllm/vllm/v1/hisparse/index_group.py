'''对应真实文件：vllm/v1/attention/backends/mla/index_group.py（:27/:165/:344）'''
"""模型侧索引组：把"共享同一份 top-k 的层"归成一圈。

真实类清单：SparseMLAIndexGroup:27（基类：消费一份稀疏索引结果的层组）
/ HiSparseMLAIndexGroup:165（子类：带每层 host-backed KV cache 的组，
register_layer 里调 create_hisparse_cache_handle 造干活者＋句柄）
/ SparseMLAIndexGroupBuilder:344（把稀疏 MLA 层指派到各自的产表层）。
"""

from vllm.v1.hisparse.runtime import create_hisparse_cache_handle


class SparseMLAIndexGroup:
    """Layers that consume one sparse-indexer result.（真实原话）

    字段（:29-35）：logical_topk_indices / physical_topk_indices /
    valid_topk_counts / side_stream / logical_topk_ready（事件）/
    physical_topk_ready / has_indexer / num_layers
    """

    def register_layer(self, vllm_config=None, *, row_width=None, kv_cache_dtype=None) -> int:
        '''登记一层：返回层号（num_layers 自增）'''
        layer_index = self.num_layers
        self.num_layers += 1
        return layer_index

    def prepare_for_batch(self, layer_index: int, attn_metadata) -> None:
        '''真实 mla/index_group.py:220：组内第 0 层前向时调
        cache(0).prepare_group_for_batch——对组里每个成员跑
        _prepare_for_batch（内含 begin_forward）'''
        self.caches[0].prepare_group_for_batch(attn_metadata)

    def set_logical_topk_ready(self, layer_index: int) -> None:
        '''只有第 0 层且带 indexer 才记录事件——换入侧（side_stream）
        的搬运等这个事件。piecewise cudagraph 模式下跳过记录
        （图内事件不能被图外等待，真实注释详述了该坑）'''
        if layer_index != 0 or not self.has_indexer:
            return
        if in_piecewise_cudagraph():
            return
        self.logical_topk_ready.record(self._current_stream())


class HiSparseMLAIndexGroup(SparseMLAIndexGroup):
    """Sparse index group with per-layer host-backed KV caches.（真实原话）"""

    def register_layer(self, vllm_config=None, *, row_width=None, kv_cache_dtype=None) -> int:
        '''重写：基类登记之外，为这一层造 HiSparse 干活者＋句柄——
        create_hisparse_cache_handle(...)（leader＝第 0 层，follower
        复用组）。此刻只有几何和空账本，没有张量（张量在绑定阶段来）'''
        layer_index = super().register_layer()
        kv_dtype = kv_cache_dtype_str_to_dtype(kv_cache_dtype, vllm_config.model_config)
        '''→ vllm/v1/hisparse/runtime.py :: create_hisparse_cache_handle'''
        cache = create_hisparse_cache_handle(
            vllm_config,
            self.logical_topk_indices.shape[1],
            is_index_group_leader=layer_index == 0,
            row_width=row_width,
            kv_dtype=kv_dtype,
        )


class SparseMLAIndexGroupBuilder:
    """Assign sparse MLA layers to their index-producing layer.（真实原话）"""

    def __init__(self, logical_topk_indices, max_decode_rows=None):
        '''持共享的 top-k 工作区（logical_topk_indices）和行数上限'''
        self.logical_topk_indices = logical_topk_indices
        self.max_decode_rows = max_decode_rows or logical_topk_indices.shape[0]
        self.current_group: SparseMLAIndexGroup | None = None

    def register_layer(self, is_index_producing_layer: bool, vllm_config=None, *, row_width=None, kv_cache_dtype=None):
        '''模型构造期逐层调：产表层（或首层）开新组——hisparse_config
        有值选 HiSparseMLAIndexGroup，否则基类；消费层进当前组。
        返回（组, 层号）'''
        if is_index_producing_layer or self.current_group is None:
            group_cls = (
                HiSparseMLAIndexGroup
                if vllm_config.attention_config.hisparse_config is not None
                else SparseMLAIndexGroup
            )
            physical_topk_indices = torch.empty(
                (self.max_decode_rows + 1, self.logical_topk_indices.shape[1])
            )
        ...
