# helper function to easily make the

def write_causal_connections(xx, filename):
    if xx < 0 or xx > 11:
        print("Please enter a valid number from 00 to 11.")
        return

    # Variables that impact both RepDel and all PayXX
    variables = ['cc', 'AY', 'AQ', 'age', 'inj_part', 'RepDel']
    nodes = variables + [f"Pay{i:02d}" for i in range(xx + 1)] + \
            [f"Pay{i:02d}_is_zero" for i in range(xx + 1)] + \
            [f"Open{i:02d}" for i in range(xx + 1)]

    with open(filename, 'w') as file:
        # Write the header for graph nodes
        file.write("Graph Nodes:\n")
        file.write(";".join(nodes) + "\n\n")
        file.write("Graph Edges:\n\n")

        # Writing impacts on RepDel (common to all)
        file.write(". cc --> RepDel\n")
        file.write(". AY --> RepDel\n")
        file.write(". AQ --> RepDel\n")
        file.write(". age --> RepDel\n")
        file.write(". inj_part --> RepDel\n\n")

        for num in range(xx + 1):
            num_str = f"{num:02d}"
            # Writing impacts on Pay variables
            for var in variables:
                file.write(f". {var} --> Pay{num_str}\n")

            # Each PayXX is an effect of all previous Pay variables
            for i in range(num):
                file.write(f". Pay{i:02d} --> Pay{num_str}\n")

            file.write("\n")

            for var in variables:
                file.write(f". {var} --> Pay{num_str}_is_zero\n")
            file.write(f". Pay{num_str}_is_zero --> Pay{num_str}\n\n")

            # Writing impacts on Open variables
            for var in variables:
                file.write(f". {var} --> Open{num_str}\n")
            if num < 11:
                file.write(f". Open{num_str} --> Open{num + 1:02d}\n")
                file.write(f". Open{num_str} --> Pay{num + 1:02d}_is_zero\n\n")

    print(f"Causal connections up to Pay{xx:02d} and related variables have been written to {filename}.")


# Example of calling the function
write_causal_connections(11, 'data/real_world/claims/full_payment_graph.txt')