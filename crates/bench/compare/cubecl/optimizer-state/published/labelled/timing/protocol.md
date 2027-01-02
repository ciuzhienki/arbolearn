# Publication Frequency on a Continuing Adam Learner

## Question

Does rebuilding the ordinary optimizer after every recorded group materially affect completion time? A training service may accept one atomic commit for several groups. Test this change separately from the cost of gradient or moment kernels. A caller that needs the intermediate states or partial success cannot substitute the longer transaction.

## Measurement

On a single idle A16 run one release test executable built against locked registry dependencies with `profile-rolling,cube-blas`. Use the same [dense data generator](../../../../../../../burn/bench/supervised/fixture.rs) as the [fixed fit](../../../../../training/supervised/README.md). Use three cases at rate 0.004. Hard labels use 17 rows with widths 12, 31, 3. Regression uses 128 rows with widths 32, 128, 8. Soft labels use one row with widths 12, 7, 3.

Use 12 seeds from 8101 to 8112. Shuffle cases within seed. Balance the order of the two processes for each case. Retain every process, its results, and any operational failures. No profiling or other work shares the device during measurements. Run a separate smoke check first if needed.

Both treatments start at Adam step one after an ordinary update. Prepare 32 resident batches by cycling the same 16 training batches after that prefix. Capture groups of eight with packed inputs. Advance the same trajectory for 34 intervals of 32 updates. Keep all weights, moments and clocks between intervals. Warm up on three intervals, then measure 31. In each interval replay groups 0, 1, 2, and 3 in order. In `each`, publish four times. In `once`, publish only at the end. Copy the changed tensors and complete the loss read for every group in both treatments. Include the final device wait.

Measure setup after the prefix through the first ready recording, and the host portion of adoption inside setup. Separately time the host code from binding the new model and moment records through replacing the learner and its private state. Include these timer calls and all publications in the outer measurement. Host time for publication cannot account for all savings. Longer transactions also share scratch allocations. Record process peak RSS and a device sample outside timed intervals. Neither estimates live tensor storage.

## Checks and Reporting

Compare all losses, weights, both moments, predictions on 512 held-out examples and validation quality. Require equal f32 data at steps 33, 129, 1089, and after one more ordinary step at 1090. Check the active clock at the first three checkpoints. At each check use classification accuracy or regression mean absolute error. Preserve failures and suppress timing conclusions for the affected case. Verify the [rollback tests](../README.md) on the same executable before timing.

Report paired P50 and P95 ratios as medians over 12 seeds, the counts below one, throughput, startup costs, publication times and memory. The unit of comparison is the process pair, with P95 at rank 30 of 31 observations. This study measures publication frequency. It cannot establish an advantage over a different compiler or a scan with fewer loss reads.
