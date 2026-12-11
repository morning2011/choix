Types of Data
=============

In order to simplify the code and speed up the implementation of algorithms,
``choix`` assumes that items are identified by consecutive integers ranging
from ``0`` to ``n_items - 1``.

Data processed by the inference algorithms in the library consist of outcomes
of comparisons between subsets of items. Specifically, four types of
observations are supported.


.. _data-pairwise:

Pairwise comparisons
--------------------

In the simplest (and perhaps the most widely-used) case, the data consist of
outcomes of comparisons between *two* items. Mathematically, we represent the
event "item :math:`i` wins over item :math:`j`" as

.. math::

   i \succ j.

In Python, we simply represent this event using a list with two integers:

.. code-block:: python

   [i, j]

By convention, the first element of the list represents the item which wins,
and the second element the item which loses.

The statistical model that ``choix`` postulates for pairwise-comparison
data is usually known as the *Bradley–Terry* model. Given parameters
:math:`\theta_1, \ldots, \theta_n`, and two items :math:`i` and :math:`j`, the
probability of the outcome :math:`i \succ j` is

.. math::

  p(i \succ j) = \frac{e^{\theta_i}}{e^{\theta_i} + e^{\theta_j}}.


.. _data-top1:

Top-1 lists
-----------

Another case arises when the data consist of choices of one item out of a set
containing *several* other items. We call these *top-1 lists*. Compared to
pairwise comparisons, this type of data is no longer restricted to comparing
only two items: comparisons can involve sets of alternatives of any size
between 2 and ``n_items``. We denote the outcome "item :math:`i` is chosen over
items :math:`j, \ldots, k`" as

.. math::

   i \succ \{j, \ldots, k\}.

In Python, we represent this event using a list with two elements:

.. code-block:: python

   [i, {j, ..., k}]

The first element of the list is an integer that represents the "winning" item,
whereas the second element is a set containing the "losing" items. Note that
this set does *not* include the winning item.

The statistical model that ``choix`` uses for these data is a straightforward
extension of the Bradley–Terry model (see, e.g., Luce 1959). Given parameters
:math:`\theta_1, \ldots, \theta_n`, winning item :math:`i` and losing
alternatives :math:`j, k, \ell, \ldots`, the probability of the corresponding
outcome is

.. math::

   p(i \succ \{j, \ldots, k\}) = \frac{e^{\theta_i}}{
       e^{\theta_i} + e^{\theta_j} + \cdots + e^{\theta_k}}.


.. _data-rankings:

Rankings
--------

Instead of observing a single choice, we might have observations that consist
of a *ranking* over a set of alternatives. This leads to a third type of data.
We denote the event "item :math:`i` wins over item :math:`j` ... wins over item
:math:`k`" as

.. math::

   i \succ j \succ \ldots \succ k.

In Python, we represent this as a list:

.. code-block:: python

   [i, j, ..., k]

The list contains the subset of items in decreasing order of preference. For
example, the list ``[2, 0, 4]`` corresponds to a ranking where ``2`` is first,
``0`` is second, and ``4`` is third.

In this case, the statistical model that ``choix`` uses is usually referred to
as the *Plackett–Luce* model. Given parameters :math:`\theta_1, \ldots,
\theta_n` and items :math:`i, j, \ldots, k`, the probability of a given ranking
is

.. math::

   p(i \succ j \succ \ldots \succ k) =
       \frac{e^{\theta_i}}{e^{\theta_i} + e^{\theta_j} + \cdots + e^{\theta_k}}
       \cdot \frac{e^{\theta_j}}{e^{\theta_j} + \cdots + e^{\theta_k}}
       \cdots.

The attentive reader will notice that this probability corresponds to that of
an independent sequence of top-1 lists over the remaining alternatives.


.. _data-rankings-ties:

Rankings with ordered tie groups
--------------------------------

Rankings may contain *ties*: several items can be observed at the same rank,
with no ordering relation between them. We represent such an observation as
an **ordered sequence of tie groups**. Each group is a sequence of item
identifiers that are tied with one another, and groups are ordered from most
preferred to least preferred. For example,

.. code-block:: python

   ((0, 1), (2,), (3, 4))

represents the event "items ``0`` and ``1`` are tied for first (in either
order), item ``2`` is next, and items ``3`` and ``4`` are tied last (in either
order)". A group containing a single item is just an ordinary ranking step, so
a strictly ordered ranking such as ``(0, 1, 2)`` is equivalently
``((0,), (1,), (2,))``.

Under the Plackett–Luce model, the probability of a tied-ranking event is the
**total** probability of all strict rankings compatible with the group order
-- that is, all the ways of ordering the items inside each tie group. This
makes the likelihood invariant to the order in which the items of a group are
listed: expanding the same tie group in different orders no longer produces
different probabilities. The function
:func:`choix.log_likelihood_rankings_ties` computes the log-probability of
these events. It uses a subset dynamic program whose cost grows as
:math:`O(k \cdot 2^k)` for a tie group of size :math:`k` -- it never enumerates
the :math:`k!` internal permutations, so a group with 12 items is handled
efficiently and accurately. Adding a constant to every parameter (which shifts
the reference zero of the preference scale) leaves the likelihood unchanged,
and data consisting entirely of singleton groups give exactly the same result
as :func:`choix.log_likelihood_rankings`.

The same likelihood is also available for a single event through
:func:`choix.log_likelihood_tied_ranking`, and the existing
:func:`choix.log_likelihood_rankings` automatically dispatches to the
tie-aware computation when it encounters grouped data.


.. _data-network:

Choices in a network
--------------------

The fourth type of data is slightly more involved. It enables the processing of
choices on networks based on marginal observations at the nodes of the network.
The easiest way to get started is to follow  `this notebook
<https://github.com/lucasmaystre/choix/tree/master/notebooks/choicerank-tutorial.ipynb>`__.

We defer to [MG17]_ for a thorough presentation of the observed data and of the
statistical model.
