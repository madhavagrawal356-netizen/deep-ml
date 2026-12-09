def evaluate(operations):
    dicti = {}
    results = []

    def get_value(cell, seen):
        if cell not in dicti:
            return 0

        if cell in seen:
            return "CYCLE"

        value = dicti[cell]

        if not value.startswith('='):
            return int(value)

        seen.add(cell)
        vals = value[1:].replace('+', ' + ').replace('-', ' - ').replace('*', ' * ').split()

        nums = []
        ops = []

        for v in vals:
            if v in ['+', '-', '*']:
                ops.append(v)
            elif v.isdigit():
                nums.append(int(v))
            else:
                nums.append(get_value(v, seen))

        i = 0
        while i < len(ops):
            if ops[i] == '*':
                nums[i] *= nums[i+1]
                nums.pop(i+1)
                ops.pop(i)
            else:
                i += 1

        result = nums[0]

        for i, op in enumerate(ops):
            if op == '+':
                result += nums[i+1]
            else:
                result -= nums[i+1]

        seen.remove(cell)
        return result

    for oper in operations:
        if oper[0] == 'set':
            dicti[oper[1]] = oper[2]
        else:
            results.append(get_value(oper[1], set()))

    return results