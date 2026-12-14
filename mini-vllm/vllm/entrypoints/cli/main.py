'''对应真实文件：vllm/entrypoints/cli/main.py'''
"""The CLI entrypoints of vLLM.（真实 docstring 原话；模块全部懒加载）"""

import argparse


def main():
    '''真实体：导入各子命令模块 → 收集子命令 → cmd.subparser_init(subparsers)
    并 set_defaults(dispatch_function=cmd.cmd)（真实 :108）→ parse → 分发'''
    from vllm.entrypoints.cli.serve import cmd_init

    parser = argparse.ArgumentParser(prog="vllm")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for subcommand in cmd_init():
        '''点 subparser_init 跳 → vllm/entrypoints/cli/serve.py'''
        subcommand.subparser_init(subparsers).set_defaults(dispatch_function=subcommand.cmd)
    args = parser.parse_args()
    '''分发：dispatch_function 是 set_defaults 绑定的 cmd'''
    args.dispatch_function(args)


if __name__ == "__main__":
    main()
