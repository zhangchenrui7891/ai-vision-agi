"""M07 demo. Learned comparison selection, explicit rules for evidence and chaining."""
import operator

OPS = {'gt': operator.gt, 'lt': operator.lt, 'eq': operator.eq,
       'ge': operator.ge, 'le': operator.le}


def decide(pred, rule, relation, threshold, implications=(), goal='condition'):
    """Require agreement on observed counts, then propagate positive/negative facts.

    An absent count is unknown, never zero. No negation by absence.
    """
    for n in (pred, rule):
        if n is not None and (type(n) is not int or n < 0):
            raise ValueError('invalid count')
    if type(threshold) is not int or relation not in OPS:
        raise ValueError('invalid predicate')
    if pred is None or rule is None:
        return 'unknown', ['missing']
    if pred != rule:
        return 'conflict', ['sources disagree']
    cond = OPS[relation](pred, threshold)
    facts = {('condition', cond)}
    log = [f'{pred} {relation} {threshold} -> {cond}']
    changed = True
    while changed:
        changed = False
        for premise, conclusion in implications:
            if premise in facts and conclusion not in facts:
                facts.add(conclusion)
                log.append(f'{premise} -> {conclusion}')
                changed = True
    if any((key, not value) in facts for key, value in facts):
        return 'conflict', log
    for truth, state in ((True, 'true'), (False, 'false')):
        if (goal, truth) in facts:
            return state, log
    return 'unknown', log
