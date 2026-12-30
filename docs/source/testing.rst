Testing and development
=======================

.. code-block:: bash

   python -m unittest discover -s tests -v
   pip install ".[docs]"
   sphinx-build -W -b html docs/source docs/_build/html

Tests cover the force-energy gradient, conservation, periodic boundaries,
constraints, damping, legacy input and safe configuration parsing.

OpenCL verification requires an installed device runtime.
