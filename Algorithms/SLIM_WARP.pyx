import numpy as np
from libc.stdint cimport int32_t
from libc.stdlib cimport rand
from libc.math cimport fabs
from libc.stdio cimport printf
from libc.time cimport time_t, time as c_time

cdef inline int cython_random(int n):
    return rand() % n


cdef int[:] precompute_nonzero_indices(URM_train_coo):
    """Precompute the list of non-zero interaction indices."""
    cdef int[:] nonzero_indices = np.arange(URM_train_coo.nnz, dtype=np.int32)
    np.random.shuffle(nonzero_indices)  # Shuffle for randomness
    return nonzero_indices


cdef inline int32_t binary_search(int32_t key, int32_t[:] array, int start, int end):
    """
    Performs binary search on a sorted array segment.

    Returns:
        The index of the key if found, else -1.
    """
    cdef int mid
    while start < end:
        mid = start + (end - start) // 2
        if array[mid] == key:
            return mid
        elif array[mid] < key:
            start = mid + 1
        else:
            end = mid
    return -1


cdef inline int32_t sample_unseen(
    int32_t user_id,
    int32_t[:] indptr,
    int32_t[:] indices,
    int n_items,
    int32_t max_attempts=100
):
    """Draw an unseen item or return -1 if the attempt limit is reached."""
    cdef int attempts = 0
    cdef int32_t neg_item_id = -1
    cdef int start_idx = indptr[user_id]
    cdef int end_idx = indptr[user_id + 1]

    while attempts < max_attempts:
        neg_item_id = cython_random(n_items)
        # Perform binary search to check if neg_item_id is in user's interactions
        if binary_search(neg_item_id, indices, start_idx, end_idx) == -1:
            return neg_item_id  # Valid negative sample
        attempts += 1
    return -1


def do_some_training_WARP(
    URM_train,
    double initial_learning_rate,
    double regularization,
    double decay_rate,
    int num_iterations,
    double[:, :] existing_item_item_S,
    double gamma  # Margin parameter for WARP
):
    """Run pairwise updates on implicit interactions, optionally resuming in place.

    Each stored interaction is a positive example. The score for an item is
    the sum of its weights over the whole user profile, including self-weights.
    The original experiment fixes rank at one, so each pair has unit weight.
    """
    if URM_train.nnz == 0:
        raise ValueError("Provide at least one interaction.")
    if max(*URM_train.shape, URM_train.nnz) > np.iinfo(np.int32).max:
        raise ValueError("Sparse indices must fit in signed 32-bit integers.")
    cdef int n_items = URM_train.shape[1]
    URM_train_csr = URM_train.tocsr().sorted_indices()
    URM_train_coo = URM_train.tocoo()
    cdef int[:] nonzero_indices = precompute_nonzero_indices(URM_train_coo)
    cdef int nnz_count = URM_train_coo.nnz
    cdef int32_t[:] indices = np.asarray(URM_train_csr.indices, dtype=np.int32)
    cdef int32_t[:] indptr = np.asarray(URM_train_csr.indptr, dtype=np.int32)
    cdef int32_t[:] coo_row = np.asarray(URM_train_coo.row, dtype=np.int32)
    cdef int32_t[:] coo_col = np.asarray(URM_train_coo.col, dtype=np.int32)

    cdef double[:, :] item_item_S
    if existing_item_item_S is not None:
        if existing_item_item_S.shape[0] != n_items or existing_item_item_S.shape[1] != n_items:
            raise ValueError("Expected a square weight matrix with one row per item.")
        item_item_S = existing_item_item_S
    else:
        item_item_S = np.zeros((n_items, n_items), dtype=np.float64)

    cdef double learning_rate = initial_learning_rate
    cdef double loss = 0.0
    cdef int user_id, item_id, neg_item_id
    cdef int index
    cdef double predicted_rating, neg_predicted_rating, violation
    cdef int profile_item_id, sample_index
    cdef int patience_counter = 0
    cdef double last_loss = float('inf')
    cdef int patience = 20
    cdef double min_delta = 1e-5
    cdef double current_loss
    cdef int start_idx
    cdef int end_idx

    cdef long elapsed_time
    cdef int next_sample_num = 0
    cdef int sample_num = 0
    cdef time_t t
    cdef long start_time = c_time(&t)

    for sample_num in range(num_iterations):
        next_sample_num = sample_num + 1

        # Sample a positive interaction from precomputed non-zero indices
        sample_index = nonzero_indices[sample_num % nnz_count]
        user_id = coo_row[sample_index]
        item_id = coo_col[sample_index]

        # Compute predicted rating for positive item
        predicted_rating = 0.0
        start_idx = indptr[user_id]
        end_idx = indptr[user_id + 1]
        for index in range(start_idx, end_idx):
            profile_item_id = indices[index]
            predicted_rating += item_item_S[profile_item_id, item_id]

        # Draw one unseen item. Only update if the pair violates the margin.
        neg_item_id = sample_unseen(user_id, indptr, indices, n_items)
        if neg_item_id == -1:
            continue  # No valid negative sample found

        # Compute predicted rating for negative item
        neg_predicted_rating = 0.0
        for index in range(start_idx, end_idx):
            profile_item_id = indices[index]
            neg_predicted_rating += item_item_S[profile_item_id, neg_item_id]

        # Check margin violation
        violation = gamma - (predicted_rating - neg_predicted_rating)
        if violation <= 0:
            continue  # No violation, skip update

        # Update item-item similarities
        for index in range(start_idx, end_idx):
            profile_item_id = indices[index]
            # Positive item update
            item_item_S[profile_item_id, item_id] += learning_rate * (
                1.0
                - regularization * item_item_S[profile_item_id, item_id]
            )
            # Negative item update
            item_item_S[profile_item_id, neg_item_id] -= learning_rate * (
                1.0
                + regularization * item_item_S[profile_item_id, neg_item_id]
            )

        # Accumulate loss
        loss += violation

        # Learning rate decay and early stopping
        if next_sample_num % 5000 == 0:
            learning_rate *= decay_rate
            current_loss = loss / next_sample_num
            if next_sample_num % 1000000 == 0:
                elapsed_time = c_time(&t) - start_time
                printf("Iteration %d: Loss = %.4f, Time Elapsed = %lds\n", next_sample_num, current_loss, elapsed_time)

            # Early stopping check
            if fabs(last_loss - current_loss) < min_delta:
                patience_counter += 1
                if patience_counter >= patience:
                    printf("Early stopping at iteration %d. Loss did not improve significantly.\n", next_sample_num)
                    break
            else:
                patience_counter = 0  # Reset if loss improved
            last_loss = current_loss

    return loss, item_item_S
