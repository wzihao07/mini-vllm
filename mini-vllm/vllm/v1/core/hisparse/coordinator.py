'''对应真实文件：vllm/v1/hisparse/coordinator.py（调度器侧驻留管家，42KB 的浓缩）'''
"""HiSparseCoordinator：驻留管家——三阶段状态机的决策者。

每步对每个 RUNNING 请求跑一次 update_residency，决定它的页"驻留还是卸载"、
什么时候该拿热区。决策（require_hot）→ 下一步分配（HotManager wholesale）→ 生效。

谁创建（真实 get_hisparse_coordinator:940-970）：
  connector.bind_kv_cache_manager(kvcm)（kvconnector.py:274）触发——
  ①扫 kvcm.coordinator.single_type_managers 各自的 .coordinator 属性找已有
    （记忆化，避免重复造）；②没有才 HiSparseCoordinator(...) 新建。
"""

HISPARSE_PHASES = ("pinned", "require_hot", "host-reading")


def get_hisparse_coordinator(kv_cache_manager, *, import_step_tokens=None) -> "HiSparseCoordinator":
    '''真实 :940-970：构造＋记忆化。返回被全部 HiSparse 组共享的驻留管家'''
    managers = tuple(kv_cache_manager.coordinator.single_type_managers)
    for manager in managers:
        coordinator = getattr(manager, "coordinator", None)
        if coordinator is not None:
            return coordinator
    '''第一次：新建，构造体内把自己挂到各族 manager 上（见 __init__ :131/:148）'''
    coordinator = HiSparseCoordinator(
        kv_cache_manager.kv_cache_config,
        managers,
        kv_cache_manager.max_model_len,
        import_step_tokens=import_step_tokens or 0,
    )
    return coordinator


class HiSparseCoordinator:
    def __init__(self, kv_cache_config, managers, max_model_len, *, import_step_tokens=0):
        '''真实 :100-160：从全族 manager 里按类型分拣，持全部三类，
        并把自己回挂到三类 manager 的 .coordinator 属性上——双向网'''
        resident_managers, hot_managers = [], []
        for group, manager in zip(kv_cache_config.kv_cache_groups, managers):
            if isinstance(manager, HiSparseResidentManager):
                resident_managers.append(manager)
            if isinstance(manager, HiSparseHotManager):
                hot_managers.append(manager)
            '''★ 回挂之一（:131-132）：Hot/Resident 也挂——不只 SourceManager'''
            if isinstance(manager, (HiSparseHotManager, HiSparseResidentManager)):
                manager.coordinator = self
        self.resident_managers = tuple(resident_managers)
        self.hot_managers = tuple(hot_managers)
        self.host_manager = None
        for manager in managers:
            if isinstance(manager, HiSparseSourceManager):
                '''真实 :145-146：host 组全局唯一（"Only one HiSparse host group"）'''
                self.host_manager = manager
                '''★ 回挂之二（:148）：SourceManager 是正主——唯一显式声明
                .coordinator 属性（stmgr.py:2235）、被绑 host 池容量'''
                manager.coordinator = self
                manager.bind_host_pool(num_host_blocks)
        self.gpu_pool = None
        '''真实 :152-153：gpu_pool＝驻留族的 block_pool（查空闲/水线用）'''
        if self.resident_managers:
            self.gpu_pool = self.resident_managers[0].block_pool
        ''':169 切换水线：热区够贵或块池紧张时才推进 require_hot'''
        hot_cost = sum(m.blocks_per_request for m in self.hot_managers)
        self.transition_watermark = max(hot_cost, kv_cache_config.num_blocks // 10)

    def advance_scheduled(self, requests) -> None:
        '''真实 :452-466：每步对每个被排上的请求跑驻留工作——
        update_residency 的唯一调用点就在这里（:465）。上游链：
        connector.build_connector_meta → connector_scheduler 侧
        （kvconnector.py:154）→ 本方法'''
        if not self.resident_managers:
            return
        for request_id, num_tokens in requests:
            '''急切写回：把还没 host 副本的封页计划进物化（脏页先镜像）'''
            self.plan_prefix_materialization(
                request_id, max(0, num_tokens - self.num_reprefillable_tokens)
            )
            self.update_residency(request_id)

    def plan_prefix_materialization(self, request_id, num_computed_tokens):
        '''真实 :467 起：Eagerly write back every sealed page that has no host copy yet'''
        ...

    def update_residency(self, request_id: str):
        """三阶段（每步每请求）：

        ① pinned（全驻留）：无热区配额。页全在显存且空闲高于水线 → 保持；
           空闲跌破水线 → 开始 unpin 干净页（每步一点）
        ② require_hot（切换）：置 require_hot 标志——只标记，不分配。
           分配发生在下一步 allocate_slots（HotManager 看到 hot_required 就 wholesale）
        ③ host-reading（读主机）：历史主要在 host，decode 每步把 top-k 选中的行
           搬回热区（resolver/LIM 干活）
        """
        state = self._get_request_state(request_id)
        free = self.gpu_pool.get_num_free_blocks()  # 真实 :438
        if state.phase == "pinned":
            if free < self.transition_watermark and self._fills_admission_window(request_id):
                for m in self.hot_managers:
                    '''一步决策'''
                    m.require_hot(request_id)
                state.phase = "require_hot"
            else:
                '''有 host 镜像的页解除驻留'''
                self._unpin_clean_pages(request_id)
        elif state.phase == "require_hot":
            '''分配已生效（下一步 allocate_slots 里）'''
            state.phase = "host-reading"

    def _unpin_clean_pages(self, request_id: str):
        '''只有"完整一页都有 host 副本"的页才 unpin——脏页必须先镜像完'''
        ...

    def _can_read_from_host(self, request_id: str) -> bool:
        '''真实 :335-339：所有 hot 族 has_hot 才允许 host 读路径'''
        return all(m.has_hot(request_id) for m in self.hot_managers)

    def _fills_admission_window(self, request_id: str) -> bool:
        '''准入窗口公式：热区够服务的请求数不足时才放新请求进来（防热区被摊薄）'''
        ...

    def _get_request_state(self, request_id): ...
