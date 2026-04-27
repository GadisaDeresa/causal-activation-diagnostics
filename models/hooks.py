"""
models/hooks.py
===============
Forward and backward hook manager.
Registers hooks on named layers and collects:
  - activations (forward pass output)
  - gradients  (backward pass gradient of output)
"""

import torch
from collections import defaultdict


class HookManager:
    """
    Registers forward and gradient hooks on specified layers.

    Usage:
        manager = HookManager(model, ["layer1", "layer2", "layer3", "layer4"])
        # forward pass
        output = model(x)
        # backward pass
        loss.backward()
        # collect
        acts  = manager.get_activations()
        grads = manager.get_gradients()
        manager.clear()
    """

    def __init__(self, model, layer_names):
        self.model       = model
        self.layer_names = layer_names
        self._activations = {}
        self._gradients   = {}
        self._handles     = []
        self._register(layer_names)

    def _register(self, layer_names):
        for name in layer_names:
            layer = self.model.get_layer(name)

            # Forward hook — captures output activation
            def make_fwd_hook(n):
                def hook(module, input, output):
                    self._activations[n] = output.detach()
                return hook

            # Backward hook — captures gradient of output
            def make_bwd_hook(n):
                def hook(module, grad_input, grad_output):
                    self._gradients[n] = grad_output[0].detach()
                return hook

            self._handles.append(
                layer.register_forward_hook(make_fwd_hook(name)))
            self._handles.append(
                layer.register_full_backward_hook(make_bwd_hook(name)))

    def get_activations(self):
        """Returns dict of layer_name -> activation tensor."""
        return dict(self._activations)

    def get_gradients(self):
        """Returns dict of layer_name -> gradient tensor."""
        return dict(self._gradients)

    def clear(self):
        """Clear stored activations and gradients."""
        self._activations.clear()
        self._gradients.clear()

    def remove(self):
        """Remove all hooks from the model."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.clear()