#' Launch the Local sensBayes Dashboard
#'
#' Explore sensory discrimination, compare priors and protocols, plan studies,
#' and fit hierarchical models in a local browser. The dashboard requires
#' the optional `shiny` and `bslib` packages.
#'
#' @param port Port to listen on, or `NULL` to let Shiny choose.
#' @param host Address to bind. Defaults to the local loopback interface.
#' @param launch.browser Open the dashboard in a browser on launch.
#' @param ... Further arguments passed to `shiny::runApp()`.
#' @return Invisibly returns when the Shiny app stops.
#' @examples
#' if (interactive()) {
#'   run_app()
#' }
#' @export
run_app <- function(port = getOption("shiny.port"), host = "127.0.0.1",
                    launch.browser = interactive(), ...) {
  deps <- c("shiny", "bslib")
  missing <- deps[!vapply(deps, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing)) {
    args <- paste(sprintf('"%s"', missing), collapse = ", ")
    stop(sprintf("Install the dashboard dependencies with install.packages(c(%s)).", args),
         call. = FALSE)
  }
  app_dir <- system.file("shiny", package = "sensBayes", mustWork = TRUE)
  invisible(shiny::runApp(app_dir, port = port, host = host,
                          launch.browser = launch.browser, ...))
}
