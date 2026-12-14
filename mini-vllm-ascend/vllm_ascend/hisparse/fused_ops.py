'''对应真实文件：vllm_ascend/hisparse/fused_ops.py（716 行，融合算子胶水层）'''
"""融合算子胶水：LIM / Copy-SFA 的批规划＋native/mock 双路径分发。

★ 常见误解澄清：胶水不是"一个 if 分支"。if self.mode == "native" 只是
分发骨架（:395/:568 两行），胶水的肉在 if 两侧——
· if 之前：FusedPlan 批规划（混合批拆装、req_id 映射、就绪协议）
· native 侧：调用签名对齐（等内核交付后核对的就是这部分）
· mock 侧：语义等价实现，算子没交付时上层链路照跑（bring-up）
· 两侧共享：readiness 协议（stale 行遮蔽）＋scratch 槽位定尺寸

本仓三连提交就是在这个文件上打转：
3afa77101 mock bring-up → d36f510ea readiness 协议＋遮蔽陈旧行
→ b6201d73f hot-fp/seq state 按 scratch slot 定尺寸
"""

import os


def fused_ops_enabled() -> bool:
    '''真实 :71：环境开关（VLLM_ASCEND_HISPARSE_FUSED_OPS）'''
    return fused_ops_mode() != "off"


def fused_ops_mode() -> str:
    '''真实 :76：三档模式——"native"（真内核）/"mock"（语义等价）/"off"'''
    mode = os.environ.get("VLLM_ASCEND_HISPARSE_FUSED_OPS", "mock")
    if mode not in ("mock", "native"):
        raise ValueError(mode)
    return mode


class FusedPlan:
    '''真实 :84：每步前向、组级的共享输入（dataclass 原样，一组内所有层共用一份）'''

    num_decode_tokens: int
    num_prefill_tokens: int
    '''混合批的拆装依据：decode 行走 LIM/Copy-SFA，prefill 行走普通 TopK＋
    既有 prefill 注意力路径（设计文档 §4.5）'''
    num_decodes: int
    block_size: int
    shared_rows: slice
    req_id_per_token: torch.Tensor
    num_valid_rows: torch.Tensor
    state_rows: torch.Tensor
    request_state: torch.Tensor
    '''就绪协议载体（真实 :35 注释）：一行 ready(-1) 当且仅当其 hot 映射
    仍有效——热表会残留陈旧行，遮蔽逻辑以此为准（d36f510ea）'''
    query_ends: torch.Tensor
    seq_lens: torch.Tensor
    num_cache_tokens: torch.Tensor
    source_table: torch.Tensor
    resident_table: torch.Tensor
    hot_table: torch.Tensor
    mock_physical_topk: torch.Tensor | None = None
    '''mock 专用：leader 层用既有 resolver 解析出的物理行——mock 路径
    复用 resolver 的真值，只 mock 融合算子本身'''


class AscendHiSparseFusedOps:
    '''真实 :106：一组一个实例，挂在工作区里，层前向经 cache_ops 取用'''

    def __init__(self, runtime, *, mode: str):
        '''真实 :109：mode 在构造时锁定（native/mock）；native 时
        _load_resolver 之后 _native 才非 None'''
        self.mode = mode
        self._native = None if mode == "mock" else self._load_native()

    def configure_payload(self, dtype) -> None:
        '''真实 :166：按 dtype 配 hot-fp/seq state 的 payload 布局
        ——尺寸一律按 scratch slot 口径（b6201d73f：max_rows=并发搬运
        上界、max_topk=indexer 选出上限）'''

    def bind_resident_pages(self, pages: int) -> None:
        '''真实 :206：驻留页数定下来后绑 resident 缓冲'''

    def plan_for_batch(self, cache, leader, attn_metadata) -> "FusedPlan | None":
        '''真实 :223：批规划入口。返回 None 表示本步回退走 swap_in
        （既有非融合路径）——dummy 批、draft 层、元数据缺席都回退。
        一个组每步只建一份 plan：leader 层跑 LIM，skip-topk 的
        follower 层直接消费同行输出'''
        ...

    def lim_select(self, plan, cache, leader, query, weights, indexer,
                   indexer_metadata, query_scale) -> torch.Tensor:
        '''真实 :365：混合批的总入口——decode 前缀走 _lim_decode，
        prefill 行走 _prefill_topk，torch.cat 拼回一个批
        （"mixed-batch support" 提交的核心就在这两段拼装）'''
        decode = self._lim_decode(plan, cache, leader, query, weights,
                                  indexer, indexer_metadata, query_scale)
        if plan.num_prefill_tokens == 0:
            return decode
        prefill = self._prefill_topk(plan, query, weights,
                                     indexer, indexer_metadata, query_scale)
        return torch.cat((decode, prefill), dim=0)

    def _lim_decode(self, plan, cache, leader, query, weights, indexer,
                    indexer_metadata, query_scale) -> torch.Tensor:
        '''真实 :383 docstring 原话："Run (or mock) the fused LIM on the
        decode prefix"——下面这行就是那个著名的 if（:395）'''
        if self.mode == "native":
            return self._native_lim(plan, cache, query, weights,
                                    indexer, indexer_metadata, query_scale)
        return self._mock_lim(plan, cache, leader, query, weights,
                              indexer, indexer_metadata, query_scale)

    def _prefill_topk(self, plan, query, weights, indexer,
                      indexer_metadata, query_scale) -> torch.Tensor:
        '''真实 :399：prefill 行的普通 TopK——融合算子只管 decode
        （prefill 首算没有 hot 状态可查）'''
        ...

    def _native_lim(self, plan, cache, query, weights, indexer,
                    indexer_metadata, query_scale) -> torch.Tensor:
        '''真实 :441：native 路径——vllm_ascend_C 融合算子的调用位。
        ★ 任务挂账中：内核交付后核对的 native 签名就在这里
        （入参对齐 b6201d73f 冻结的 scratch 口径）'''
        return self._native.hisparse_fused_lim(plan, cache, query, weights)

    def _mock_lim(self, plan, cache, leader, query, weights, indexer,
                  indexer_metadata, query_scale) -> torch.Tensor:
        '''真实 :500：mock 路径——leader 层先用既有 resolver 解析
        （plan.mock_physical_topk），再按 LIM 语义拼输出；follower 层
        swap_in 复用同一份解析。mock 的价值：算子未交付时上层链路
        照跑，且输出可作 native 的对拍真值'''
        ...

    def copy_sfa(self, plan, cache, leader, query, query_rope,
                 scale: float) -> torch.Tensor:
        '''真实 :557 docstring 原话："Run (or mock) Copy-SFA for this
        layer's decode rows; [T,N,512]"——产出 [T,N,512] 的注意力输入'''
        self._ensure_payload(query.dtype)
        if self.mode == "native":  # :568 第二个 if
            return self._native_copy_sfa(plan, cache, query, query_rope, scale)
        physical = plan.mock_physical_topk
        if cache is not leader:
            # follower 不重解析，swap_in 共享 leader 的解析结果后自行搬行
            physical = cache.swap_in(plan.req_id_per_token, ...)
        ...

    def _native_copy_sfa(self, plan, cache, query, query_rope, scale) -> torch.Tensor:
        '''真实 :586：Copy-SFA 的 native 调用位（同任务挂账）'''
        return self._native.hisparse_fused_copy_sfa(plan, cache, query, query_rope, scale)

    def _mock_attention(self, plan, physical, cache, leader, query,
                        query_rope, scale) -> torch.Tensor:
        '''真实 :633：mock 的行gather＋注意力（小规模语义实现）'''
        ...

    def _load_native(self):
        '''真实 :680：import vllm_ascend_C 取融合算子句柄；失败则
        raise（native 模式下算子缺失是硬错误，不静默降级）'''
        ...


def create_fused_ops(runtime, **kwargs) -> "AscendHiSparseFusedOps | None":
    '''真实 :698：工厂入口（backend/cache_ops 绑定期调）——
    fused_ops_enabled() 为假时返回 None，走既有 swap_in 路径'''
    if not fused_ops_enabled():
        return None
    return AscendHiSparseFusedOps(runtime, mode=fused_ops_mode(), **kwargs)
