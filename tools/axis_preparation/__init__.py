"""Axis preparation (a tool, not a pipeline step): select axis sets from a large antonym list.

    python tools/axis_preparation/prepare_axes.py embed | select | confirm --from F | write ...

axis_preparation.py holds the logic, prepare_axes.py the command line. Results go to
data/axis_preparation/; the axis files it writes go to steps/s5_microframe/resources/axes/.
"""
