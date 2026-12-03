from typing import *

# --------------------------------------
from pathlib import Path

# --------------------------------------
import numpy as np

# --------------------------------------
import sys

# --------------------------------------
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OMP_PROC_BIND"] = "CLOSE"
os.environ["GOMP_CPU_AFFINITY"] = "0-3"

# --------------------------------------
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# --------------------------------------
import torch as pt

# --------------------------------------
from functools import partial

# --------------------------------------
from concurrent.futures import ProcessPoolExecutor

# --------------------------------------
from loguru import logger
log_format = "<green>{time:YYYY-MM-DD@HH:mm:ss}</green> | <level>{message}</level>"
log_config = {
    "handlers": [
        {
            "sink": sys.stdout,
            "format": log_format,
        }
    ]
}
logger.configure(**log_config)

# --------------------------------------
import pygmo as pg


class graph_torso_udp:
    """
    UDP (User-Defined Problem) class for the Graph Torso problem of the
    SpOC 3 - a competition that is part of the GECCO 2024 conference.

    Synopsis
    ========
    Given a graph of nodes and edges, the objective is to find a (sparse) subgraph
    (referred to as the torso), such that it has as many nodes as possible and as
    few edges as possible.

    The torso is constructed by removing 'components' (also subgraphs) from the original graph
    and adding edges to the remaining torso candidate between any two nodes that were connected
    to any node of the removed component.

    The formal specification of the problem and all constraints and objectives
    can be found on its page on the Optimise platform:

    https://optimize.esa.int/

    For more information about the competition, please refer to the competition website:

    https://www.esa.int/gsp/ACT/news/spoc-2024/

    This class conforms to the pygmo UDP format.
    """

    def __init__(
        self,
        file_path: Union[Path, str],
        max_tw: int = 500,
        max_workers: int = 10,
    ):
        '''
        This class takes three initialisation parameters.

        Args:
            file_path (Union[Path, str]):
                The graph file (in edge list format)

            max_tw (int, optional):
                Maximal treewidth (used for a sanity check during the evaluation).
                Defaults to 500.

            max_workers (int, optional):
                The maximal number of parallel workers (for batch evaluation).
                Defaults to 10.
        '''

        # Get the dataset path
        self.graph_file_path = self._get_graph_file_path(Path(file_path))

        # The number of nodes
        self.n_nodes = 0

        # A PyTorch tensor representing the graph.
        self.graph = None

        # Maximal tree width.
        self.max_tw = max_tw

        # Maximal number of parallel workers.
        self.max_workers = max_workers

        # Load the graph from a graph archive.
        self._load_graph()

    def _load_graph(self) -> None:
        """
        Load the graph from a text file with edge list values
        into a PyTorch Tensor object.
        """

        try:

            if self.graph_file_path.suffix != ".gr":
                raise SystemExit("Invalid graph file")

            # Load the graph
            with open(self.graph_file_path) as edgelist:
                content = [line.strip().split(" ") for line in edgelist.readlines()]

            # Extract the edges as indices for the matrix
            edges = pt.tensor(
                [[int(line[0]), int(line[1])] for line in content],
                dtype=pt.int32,
            )

            # Number of nodes
            self.n_nodes = edges.max() + 1

            # PyTorch version of the graph
            self.graph = pt.zeros((self.n_nodes, self.n_nodes), dtype=pt.bool).cpu()

            self.graph[edges[:, 0], edges[:, 1]] = True
            self.graph[edges[:, 1], edges[:, 0]] = True

        except Exception as e:
            logger.info(f"Error loading the graph from {self.graph_file_path}")
            raise ValueError(e)

    def _get_graph_file_path(
        self,
        path: Path,
    ) -> Path:
        """
        A convenience function that searches for a graph file
        in a hierarchy of directories.

        Args:
            path (Path):
                The (relative) file path.

        Raises:
            FileNotFoundError:
                Raises an error if the file does not exist.

        Returns:
            Path:
                A filesystem path.
        """

        fpath = str(path)
        root = Path(__file__)
        for _ in range(len(root.parents)):
            root = root.parent.resolve().absolute()
            path = root / fpath

            if path.exists():
                break

        if not path.exists():
            raise FileNotFoundError(f"File '{path}' does not exist.")

        return Path(path)

    def _unpack(
        self,
        xs: np.ndarray,
    ) -> np.ndarray:
        """
        Unpack a flattened population of chromosomes.

        Args:
            xs (np.ndarray):
                Flattened chromosomes.

        Returns:
            np.ndarray:
                Unpacked chromosomes.
        """
        # Chromosome length
        cl = self.n_nodes + 1
        return np.array(
            [xs[index * cl : (index + 1) * cl] for index in range(len(xs) // cl)]
        )

    def _plot(
        self,
        xs: np.ndarray,
        fitness_array: np.ndarray,
        ax: plt.Axes,
    ) -> None:
        """
        Simple visualisation of the Pareto front for a population of chromosomes.

        Args:

            xs (np.ndarray):
                A flattened array of chromosomes.

            fitness_array (np.ndarray):
                An array of fitness values for multiple chromosomes.

            ax (plt.Axes):
                A Matplotlib figure axis.
        """

        # Indices of the nondominated front individuals
        idx_nondominated = pg.non_dominated_front_2d(fitness_array).astype(np.int32)

        # Reference point (the default is the number of nodes for both objectives).
        ref_point = np.array([len(xs[0]), len(xs[0])])

        # Non-dominated fitness values
        fitnesses_nondominated = fitness_array[idx_nondominated]

        # Compute the hypervolume to verify that its computation only depends on the nondominated front
        hv = pg.hypervolume(points=fitness_array)
        hv_nond = pg.hypervolume(points=fitnesses_nondominated)

        # The two resulting values above must be identical.
        # Abort if they are not.
        if hv.compute(ref_point) != hv_nond.compute(ref_point):
            return ax

        # now let's plot the dominated and nondominated individuals:
        # Plot the first vector with faint colors
        ax.scatter(
            fitness_array[:, 0],
            fitness_array[:, 1],
            color="blue",
            label="Dominated fitness",
            alpha=0.2,
            s=50,
        )

        # Plot the second vector with brighter colors and slightly bigger markers
        ax.scatter(
            fitnesses_nondominated[:, 0],
            fitnesses_nondominated[:, 1],
            color="red",
            alpha=0.8,
            label="Nondominated front",
            s=60,
        )

        # Add labels and a title
        ax.set_xlabel("Maximum Degree")
        ax.set_ylabel("Threshold")
        ax.set_title("Fitness landscape")

        # Add a legend
        ax.legend()

        # Display the grid
        ax.grid(True)

    def _perm2fitness(
        self,
        perm: np.ndarray,
        t: int,
        index: int = 0,
        log: bool = False,
    ):
        """
        Computes the fitness from a given permutation and threshold.

        Args:
            perm (np.ndarray):
                A permutation of the node IDs.

            t (int):
                A threshold (cutoff point) beyond which the fitness is evaluated.

            index (int):
                The chromosome index. Only useful for logging in the batch evaluation mode.

            log (bool, optional):
                Verbose output. Defaults to False.

        Returns:
            int:
                The degree of the torso.
        """

        # Initialise the running degree and the maximal degree
        degree = 0
        max_degree = 0

        # Initialise a 'working' graph, which will eventually be the torso
        torso = self.graph.clone()

        # Iterate over the node IDs in the permutation
        for step, vertex in enumerate(perm):
            # Get all existing edges
            nz = pt.where(torso[vertex])[0]

            # Compute the degree as the total number of edges
            degree = len(nz)

            # Check if the current step is higher than the threshold.
            # If it is, also check if the degree is higher than the current fitness.
            # If yes, update the fitness.
            if step >= t and degree > max_degree:
                max_degree = degree

            # Abort the evaluation if the degree is higher
            # than the maximum treewidth.
            # If yes, return a default fitness value and the current torso.
            if degree > self.max_tw:
                max_degree = self.max_tw + 1
                break

            # Get all the edge combinations for vertices adjacent to the current one
            edges = pt.combinations(nz, 2)

            # Connect all the adjacent vertices
            if len(edges) > 0:
                torso[edges[:, 0], edges[:, 1]] = True
                torso[edges[:, 1], edges[:, 0]] = True

            # Remove the node from the torso
            torso[vertex, nz] = False
            torso[nz, vertex] = False

        if log:
            logger.info(f"Chromosome {index:>3d} | Degree: {max_degree:>4d}")

        # Return the fitness
        return max_degree

    """
    ######################
        Public methods
    ######################
    """

    def fitness(
        self,
        x: np.ndarray,
        index: int = 0,
        log: bool = False,
    ) -> List[float]:
        """
        Computes the constraints and the fitness of the provided chromosome.
        There are two objectives: the degree of the torso and the threshold.

        Args:
            x (np.ndarray):
                A chromosome consisting of a permutation of all nodes in the graph
                and a single number representing the threshold.

            index (int):
                The chromosome index. Only useful for logging in the batch evaluation mode.

            log (bool, optional):
                Verbose output. Defaults to False.

            plot (bool, optional):
                Plot flag. Defaults to False.

        Returns:
            List[int]:
                A list containing the degree of the torso (the first objective)
                and the threshold (the second objective).
        """

        # Logging
        if log:
            logger.info(f"==[ Fitness evaluation started for chromosome {index}")

        # Make sure that all the entries are integers
        x = np.array(x, dtype=np.int32)

        # Compute the fitness.
        # ==================================================

        # Extract the permutation and the cutoff point
        perm, t = x[:-1], x[-1]

        # Check that there are no repetitions in any of the entries of the chromosome
        if len(set(perm)) != len(perm):
            return [self.max_tw + 1, self.n_nodes]

        # Compute the fitness from the permutation and the threshold
        f = self._perm2fitness(perm, t, index, log)

        # Create the fitness vector
        fitness = [f, t]

        return fitness

    def batch_fitness(
        self,
        xs: np.ndarray,
        log: bool = False,
        max_workers: int = None,
    ) -> np.ndarray:
        """
        Batch fitness evaluation.

        This method expects a flattened array of chromosomes,
        where all the chromosomes are concatenated into a long 1D array.

        Args:

            xs (np.ndarray):
                A flattened array of chromosomes.

            log (bool, optional):
                Verbose output. Defaults to False.

            max_workers (int, optional):
                The maximum number of workers to use for
                evaluating chromsomes in parallel. Defaults to None.

        Returns:
            np.ndarray:
                A flattened array of fitness values, where the first n elements
                correspond to the fitness values of the first chromosome, the next
                n elements correspond to those of the second chromosome, and so forth.
        """

        if max_workers is None:
            max_workers = self.max_workers

        # We have to unpack the flattened chromosomes into
        # a list of individual chromosomes since that is what
        # the fitness() function expects.
        chromosomes = self._unpack(xs)

        # Arguments for the fitness evaluation function.
        # args = [(chromosome, index) for index, chromosome in enumerate(chromosomes)]
        indices = list(range(len(chromosomes)))

        # Flattened fitness array (length = number of objectives * number of chromosomes).
        fitness_array = []
        with ProcessPoolExecutor(max_workers=max_workers) as ppe:
            for result in ppe.map(
                partial(self.fitness, log=log),
                chromosomes,
                indices,
            ):
                fitness_array.extend(result)

        return fitness_array

    def get_nobj(self) -> int:
        """
        The number of objectives.

        There are two objectives for this challenge:
        - Maximise the number of nodes in the torso
        - Minimise the number of edges in the torso

        Returns:
            int:
                The number of objectives.
        """
        return 2

    def get_nix(self) -> int:
        """
        The number of integer components of the chromosome.

        Each item in the chromosome is a node,
        so the chromosome contains *only* integers.

        There are N nodes and one cutoff point, so the number of
        integer components is N + 1.

        Returns:
            int:
                The number of integer components of the chromosome.
        """
        return self.n_nodes + 1

    def get_bounds(self) -> Tuple[np.ndarray]:
        """
        Bounds for all chromosome elements.

        Returns:
            Tuple[np.ndarray]:
                Bound constraint violations for each element in the chromosome.
        """

        lb = [0] * (self.n_nodes + 1)
        ub = [self.n_nodes - 1] * (self.n_nodes + 1)

        return (lb, ub)

    def pretty(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Fitness evaluation function with pretty printing.

        Args:
            x (np.ndarray):
                A chromosome.
        """

        fitness_array = self.fitness(x, log=True)

        return fitness_array

    def plot(
        self,
        xs: np.ndarray,
        ax: plt.Axes,
        log: Optional[bool] = False,
    ) -> np.ndarray:
        """
        Plot the Pareto front computed from a population of chromosomes.

        Args:
            x (np.ndarray):
                A flattened list of chromosome in the format required by batch_fitness().

            log (Optional[bool], optional):
                Verbose output. Defaults to False.

        Returns:
            FigAxes:
                Plot of the Pareto front.
        """

        # Compute the fitness values for all chromosomes
        fitness_array = np.array(self.batch_fitness(xs, log=log), dtype=np.float32)

        # Unpack the chromosomes
        chromosomes = self._unpack(xs)

        # Plot the Pareto front
        self._plot(chromosomes, fitness_array.reshape(-1, 2), ax=ax)

        return fitness_array

    def example(
        self,
        N: int = 20,
    ) -> np.ndarray:
        """
        Generates N random chromosomes that satisfy the problem constraints.

        Args:
            N (int):
                The number of chromosomes to generate.

        Returns:
            np.ndarray:
                A matrix of valid chromosomes (N x self.n_nodes).
        """

        xs = []

        for _ in range(N):
            # Create a number of solutions
            x = np.zeros((self.n_nodes + 1,), dtype=np.int32)
            nodes = np.arange(self.n_nodes, dtype=np.int32)
            np.random.shuffle(nodes)
            x[:-1] = nodes
            x[-1] = np.random.randint(0, self.n_nodes)
            xs.append(x)

        return np.array(xs)


udp = graph_torso_udp("data/spoc3/torso/easy.gr")


def combine_scores(points: np.ndarray) -> float:
    """
    Function for aggregating single solutions into
    a single combined score by using hypervolume indicator.

    The combined score is the score shown on the leaderboard.

    Args:
        points (np.ndarray):
            Fitness points.

    Returns:
        float:
            Combined score.
    """
    # Reference point for computing the HV
    ref_point = np.array([udp.n_nodes, udp.n_nodes])

    if len(points) == 0:
        return 0.0
    else:
        hv = pg.hypervolume(points)
        return -hv.compute(ref_point)
