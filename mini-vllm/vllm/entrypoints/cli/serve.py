'''对应真实文件：vllm/entrypoints/cli/serve.py（:48 起）'''
"""`serve` 子命令：注册参数、分发到 api_server 入口。"""

import argparse


class ServeSubcommand(CLISubcommand):
    """The `serve` subcommand for the vLLM CLI.（真实原话）"""

    name = "serve"

    def subparser_init(self, subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
        '''真实 :160-174：建 `vllm serve` 子解析器 → make_arg_parser 注册全部 flags'''
        serve_parser = subparsers.add_parser(self.name, help="Launch a local OpenAI-compatible API server")
        '''点 make_arg_parser 跳 → vllm/entrypoints/common/cli_args.py'''
        from vllm.entrypoints.common.cli_args import make_arg_parser

        serve_parser = make_arg_parser(serve_parser)
        serve_parser.epilog = VLLM_SUBCMD_PARSER_EPILOG.format(subcmd=self.name)
        return serve_parser

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        '''真实 :54-156：model_tag 优先级、grpc 分支、headless、
        LB 模式检测（external/hybrid/multi-port 互斥）、api_server_count 默认，
        最后 uvloop 跑 run_server'''
        if getattr(args, "model_tag", None) is not None:
            args.model = args.model_tag
        '''点 run_server 跳 → vllm/entrypoints/launchers/api_server/entry.py'''
        from vllm.entrypoints.launchers.api_server.entry import run_server

        import uvloop

        uvloop.run(run_server(args))


def cmd_init() -> list:
    ''':177 返回子命令实例列表（main 组装解析器表用）'''
    return [ServeSubcommand()]
