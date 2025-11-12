"""Code related to argument linking."""

import re
from argparse import SUPPRESS
from argparse import Action as ArgparseAction
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from typing import Any, Callable, List, Optional, Tuple, Type, Union

from ._actions import (
    Action,
    ActionConfigFile,
    _ActionConfigLoad,
    _ActionPrintConfig,
    _ActionSubCommands,
    _find_parent_action,
    filter_default_actions,
)
from ._namespace import Namespace, split_key_leaf
from ._parameter_resolvers import get_signature_parameters
from ._type_checking import ArgumentParser, _ArgumentGroup

__all__ = ["ArgumentLinking"]


def find_parent_or_child_actions(
    parser: "ArgumentParser",
    key: str,
    exclude: Optional[Union[Type[ArgparseAction], Tuple[Type[ArgparseAction], ...]]] = None,
) -> Optional[List[ArgparseAction]]:
    found: List[ArgparseAction] = []
    action = _find_parent_action(parser, key, exclude=exclude)
    if action is not None:
        found = [action]
    else:
        actions = filter_default_actions(parser._actions)
        if exclude is not None:
            actions = [a for a in actions if not isinstance(a, exclude)]
        prefix = key + "."
        found = [a for a in actions if a.dest.startswith(prefix)]
    return None if found == [] else found


def find_subclass_action_or_class_group(
    parser: "ArgumentParser",
    key: str,
    exclude: Optional[Union[Type[ArgparseAction], Tuple[Type[ArgparseAction], ...]]] = None,
) -> Optional[Union[ArgparseAction, "_ArgumentGroup"]]:
    from ._typehints import ActionTypeHint

    action = _find_parent_action(parser, key, exclude=exclude)
    if ActionTypeHint.is_subclass_typehint(action):
        return action
    key_set = {key, split_key_leaf(key)[0]}
    for group in parser._action_groups:
        if getattr(group, "dest", None) in key_set and hasattr(group, "instantiate_class"):
            return group
    return None


apply_config_skip: ContextVar = ContextVar("apply_config_skip", default=False)


@contextmanager
def skip_apply_links():
    t = apply_config_skip.set(True)
    try:
        yield
    finally:
        apply_config_skip.reset(t)


class DirectedGraph:
    def __init__(self):
        self.nodes = []
        self.edges_dict = defaultdict(list)

    def add_edge(self, source, target):
        for node in [source, target]:
            if node not in self.nodes:
                self.nodes.append(node)
        self.edges_dict[self.nodes.index(source)].append(self.nodes.index(target))

    def get_topological_order(self):
        exploring = [False] * len(self.nodes)
        visited = [False] * len(self.nodes)
        order = []
        for source in range(len(self.nodes)):
            if not visited[source]:
                self.topological_sort(source, exploring, visited, order)
        return [self.nodes[n] for n in order]

    def topological_sort(self, source, exploring, visited, order):
        exploring[source] = True
        for target in self.edges_dict[source]:
            if exploring[target]:
                raise ValueError(
                    f"Graph has cycles, found while checking {self.nodes[source]} --> " + self.nodes[target]
                )
            elif not visited[target]:
                self.topological_sort(target, exploring, visited, order)
        visited[source] = True
        exploring[source] = False
        order.insert(0, source)


class ActionLink(Action):

    def __init__(self, parser, source: Union[str, Tuple[str, ...]], target: str, compute_fn: Optional[Callable]=None, apply_on: str='parse'):
        """Initialize an argument link between source and target arguments."""
        if not hasattr(parser, "_links_group"):
            parser._links_group = parser.add_argument_group("Argument links")
        self.parser = parser
        self.source = self._parse_source(source)
        self.target = self._parse_target(target)
        self.compute_fn = compute_fn
        if apply_on not in {"parse", "instantiate"}:
            raise ValueError("apply_on must be either 'parse' or 'instantiate'")
        self.apply_on = apply_on
        self._initial_input_checks(source, target)
        parser._links_group._add_action(self)

    def get_kwargs(self) -> dict:
        """Get the keyword arguments for this action."""
        return {
            "source": self.source,
            "target": self.target,
            "compute_fn": self.compute_fn,
            "apply_on": self.apply_on,
        }

    def _initial_input_checks(self, source, target):
        """Validate the source and target arguments."""
        if isinstance(source, str):
            source = (source,)
        for src in source:
            if not isinstance(src, str):
                raise ValueError(f"Source must be string or tuple of strings, got {type(src)}")
        if not isinstance(target, str):
            raise ValueError(f"Target must be string, got {type(target)}")

    def __call__(self, *args, **kwargs):
        """Execute the action when parsing arguments."""
        pass  # Links are applied separately through apply_*_links methods

    def _check_type(self, value, cfg=None):
        """Check if the value matches the expected type for the target."""
        return True  # Type checking is handled by the target action

    def call_compute_fn(self, args):
        """Call the compute function with source values."""
        if self.compute_fn is None:
            if len(args) == 1:
                return args[0]
            return args
        return self.compute_fn(*args)

    @staticmethod
    def apply_parsing_links(parser: 'ArgumentParser', cfg: Namespace) -> None:
        """Apply all links marked for parsing stage."""
        if apply_config_skip.get():
            return
        for action in get_link_actions(parser, "parse"):
            source_values = [cfg.get(src) for src, _ in action.source]
            if None not in source_values:
                value = action.call_compute_fn(source_values)
                ActionLink.set_target_value(action, value, cfg, parser.logger)

    @staticmethod
    def apply_instantiation_links(parser, cfg, target=None, order=None):
        """Apply all links marked for instantiation stage."""
        if apply_config_skip.get():
            return
        if order is None:
            order = ActionLink.instantiation_order(parser)
        for action in get_link_actions(parser, "instantiate"):
            if target is None or action.target[0] == target:
                source_values = [cfg.get(src) for src, _ in action.source]
                if None not in source_values:
                    value = action.call_compute_fn(source_values)
                    ActionLink.set_target_value(action, value, cfg, parser.logger)

    @staticmethod
    def get_nested_links(parser, action):
        """Get links nested within the given action."""
        return []

    @staticmethod
    def set_target_value(action: 'ActionLink', value: Any, cfg: Namespace, logger) -> None:
        """Set the computed value to the target in the configuration."""
        target_key, target_action = action.target
        if target_action is not None:
            value = target_action._check_type(value, cfg)
        cfg[target_key] = value

    @staticmethod
    def instantiation_order(parser):
        """Determine the order for applying instantiation links."""
        graph = DirectedGraph()
        actions = get_link_actions(parser, "instantiate")
        for action in actions:
            for src, _ in action.source:
                graph.add_edge(src, action.target[0])
        return graph.get_topological_order()

    @staticmethod
    def reorder(order, components):
        """Reorder components based on the given order."""
        return sorted(components, key=lambda x: order.index(x) if x in order else len(order))

    @staticmethod
    def strip_link_target_keys(parser, cfg):
        """Remove keys from cfg that are targets of links."""
        if not hasattr(parser, "_links_group"):
            return
        for action in parser._links_group._group_actions:
            if action.target[0] in cfg:
                del cfg[action.target[0]]

    def _parse_source(self, source):
        """Parse source argument into list of (key, action) pairs."""
        if isinstance(source, str):
            source = (source,)
        return [(src, _find_parent_action(self.parser, src)) for src in source]

    def _parse_target(self, target):
        """Parse target argument into (key, action) pair."""
        return (target, _find_parent_action(self.parser, target))


def get_link_actions(parser: "ArgumentParser", apply_on: str, skip=set()) -> List[ActionLink]:
    if not hasattr(parser, "_links_group"):
        return []
    return [a for a in parser._links_group._group_actions if a.apply_on == apply_on and a not in skip]


def is_nested_instantiation_link(action: ActionLink) -> bool:
    from ._typehints import ActionTypeHint

    target_key, target_action = action.target
    assert target_action
    return (
        target_key.startswith(f"{target_action.dest}.init_args.")
        and ActionTypeHint.is_subclass_typehint(target_action)
        and all(a is target_action for _, a in action.source)
        and all(k.startswith(f"{target_action.dest}.") for k, _ in action.source)
    )


class ArgumentLinking:
    """Method for linking arguments."""

    def link_arguments(
        self,
        source: Union[str, Tuple[str, ...]],
        target: str,
        compute_fn: Optional[Callable] = None,
        apply_on: str = "parse",
    ):
        """Makes an argument value be derived from the values of other arguments.

        Refer to :ref:`argument-linking` for a detailed explanation and examples.

        Args:
            source: Key(s) from which the target value is derived.
            target: Key to where the value is set.
            compute_fn: Function to compute target value from source.
            apply_on: At what point to set target value, 'parse' or 'instantiate'.

        Raises:
            ValueError: If an invalid parameter is given.
        """
        ActionLink(self, source, target, compute_fn, apply_on)
