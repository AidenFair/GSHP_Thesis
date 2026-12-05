# Usage: Rscript train_test.R simulated_features.csv measured_features.csv output_directory
# The inputs must be the Table 4 features and the labels after the Eq. (15) relabeling.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) stop("Pass simulated CSV, measured CSV and a new output directory.")
if (!requireNamespace("e1071", quietly = TRUE)) stop("The paper uses the R package e1071.")
if (normalizePath(args[1]) == normalizePath(args[2])) stop("Two distinct data exports are required.")
out <- args[3]
if (file.exists(out)) stop("Choose a new output directory to preserve earlier results.")

features <- c("Tc_C", "Te_C", "SC_K", "SH_K", "Psuc_kPa", "PLL_kPa", "Tci_C", "Tei_C")
sim_support <- c("EA"=136, "EA+LL"=32, "LL"=352, "NF"=380, "OC"=352, "OC+EA"=32,
                 "OC+EA+LL"=36, "OC+LL"=372, "UC"=352, "UC+EA"=32,
                 "UC+EA+LL"=36, "UC+LL"=372)
lab_support <- c("EA"=11, "LL"=19, "NF"=36, "OC"=5, "OC+LL"=6, "UC"=10, "UC+LL"=9)
load_export <- function(path, expected) {
    tab <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
    needed <- c("case_id", "target", features)
    if (anyDuplicated(names(tab)) || !all(needed %in% names(tab))) stop("Missing or ambiguous input columns.")
    if (anyNA(tab$case_id) || any(!nzchar(as.character(tab$case_id))) || anyDuplicated(tab$case_id)) {
        stop("Every row requires a unique nonempty case identifier in its own export.")
    }
    if (anyNA(tab$target) || !all(tab$target %in% names(expected))) stop("Unexpected fault labels.")
    support <- table(factor(tab$target, levels = names(expected)))
    if (!all(as.integer(support) == unname(expected))) stop("Label counts differ from the published protocol.")
    if (!all(vapply(tab[features], is.numeric, logical(1)))) stop("Feature columns must be numeric.")
    if (!all(is.finite(as.matrix(tab[features])))) stop("Non-finite thermodynamic response.")
    tab
}

sim <- load_export(args[1], sim_support)
lab <- load_export(args[2], lab_support)
# C and gamma are the reported optima of ten-fold cross-validation on simulated data.
# e1071 uses LIBSVM's one-against-one voting. scale=TRUE is the package default;
# the article does not state whether its authors changed it.
model <- e1071::svm(x = sim[features], y = factor(sim$target, levels = names(sim_support)),
                    type = "C-classification", kernel = "radial", cost = 10, gamma = 1,
                    scale = TRUE)
pred <- predict(model, newdata = lab[features])
cm <- table(actual = factor(lab$target, levels = names(sim_support)),
            predicted = factor(pred, levels = names(sim_support)))
actual <- rowSums(cm)
predicted <- colSums(cm)
present <- actual > 0
tp <- diag(cm)
precision <- ifelse(predicted > 0, tp / pmax(predicted, 1), 0)
recall <- tp[present] / actual[present]
f1 <- 2 * tp[present] / (actual[present] + predicted[present])
weights <- actual[present] / sum(actual)
metrics <- data.frame(n = sum(actual), accuracy = sum(tp) / sum(actual),
                      balanced_accuracy = mean(recall), weighted_f1 = sum(weights * f1))
if (!dir.create(out, recursive = TRUE)) stop("Could not create output directory.")
write.csv(data.frame(case_id = lab$case_id, actual = lab$target, predicted = as.character(pred)),
          file.path(out, "predictions.csv"), row.names = FALSE)
write.csv(as.matrix(cm), file.path(out, "confusion_actual_rows.csv"))
write.csv(data.frame(label = names(actual[present]), support = unname(actual[present]),
                     precision = unname(precision[present]), recall = unname(recall), f1 = unname(f1)),
          file.path(out, "class_metrics.csv"), row.names = FALSE)
write.csv(metrics, file.path(out, "metrics.csv"), row.names = FALSE)
writeLines(capture.output(sessionInfo()), file.path(out, "R-session.txt"))
saveRDS(model, file.path(out, "e1071-model.rds"))
print(metrics)
