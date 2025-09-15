# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import os
import pathlib
import sys
sys.path.insert(0, pathlib.Path(__file__).parents[2].resolve().as_posix())
# sys.path.insert(0, pathlib.Path(__file__).parents[2].joinpath("NssMPC/crypto/primitives").resolve().as_posix())
#配置路径的原则是要用的文件夹刚好在该路径之下

project = 'NssMPClib'
copyright = '2024, XDU NSSLab'
author = 'XDU NSSLab'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.autosectionlabel',
    'sphinx.ext.mathjax'
]

templates_path = ['_templates']
exclude_patterns = []

#渲染时显示的方法选择
autodoc_default_options = {
    'special-members': True,  # 列出你希望显示的特殊方法
    'members': True,
    'exclude-members': '__dict__, __weakref__, __hash__, __module__, __annotations__',
}
#'undoc-members': True,  # 显示未注释的成员（可选）
#'private-members': True  # 显示私有成员（可选）
autodoc_member_order = 'bysource'

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'furo'
html_static_path = ['_static']
