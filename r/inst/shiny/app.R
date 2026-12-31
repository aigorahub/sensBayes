# Local sensory discrimination and study-design dashboard.
library(shiny)
source(system.file("shiny", "helpers.R", package = "sensBayes", mustWork = TRUE),
       local = TRUE)

prior_ui <- function(id, label, family = "HalfNormal", scale = 1.5, history = FALSE) {
  choices <- dashboard_prior_families
  if (history) choices <- c(
    choices, paste0(names(dashboard_history_presets), " (synthetic)"),
    "Your past tests (sample data)" = "Your past tests")

  fields <- function(select, options) conditionalPanel(
    paste0("['", paste(options, collapse = "','"), "'].includes(input['",
           id, "_family'])"), select)
  tags$details(
    tags$summary(label),
    selectInput(paste0(id, "_family"), "Family", choices, selected = family),
    fields(numericInput(paste0(id, "_loc"), "Location", 0),
           c("Normal", "TruncatedNormal")),
    fields(numericInput(paste0(id, "_scale"), "Scale", scale, min = 0.00001),
           c("HalfNormal", "Normal", "TruncatedNormal")),
    fields(fluidRow(
      column(6, numericInput(paste0(id, "_lo"), "Lower bound", 0)),
      column(6, numericInput(paste0(id, "_hi"), "Upper bound", 8))
    ), c("TruncatedNormal", "Uniform"))
  )
}

interval_ui <- function(id) {
  numericInput(paste0(id, "_hdi"), "Interval level", 0.95,
               min = 0.5, max = 0.99, step = 0.01)
}

delta_ui <- function(id, default = 1) {
  numericInput(paste0(id, "_rope"), "Smallest d′ that matters", default, min = 0.01, step = 0.01)
}

details <- function(...) tags$details(class = "dashboard-details", tags$summary("Details"), ...)
fields <- function(...) tags$div(class = "dashboard-fields", ...)
takeaway <- function(id) tags$div(class = "dashboard-takeaway", textOutput(id))

preset_names <- names(dashboard_compare_presets())
preset_ids <- c("small", "clear", "large", "all", "below")

rat_presets <- dashboard_ratings_presets()
rank_presets <- dashboard_ranking_presets()

ratings_panel <- function() bslib::nav_panel("Ratings",
  fields(
    selectInput("rat_dataset", "Dataset", c(names(rat_presets), "Your data")),
    selectInput("rat_scale", "Scale type", dashboard_ratings_scales),
    numericInput("rat_delta", "Smallest d′ that matters", 0.5, min = 0.01, step = 0.01),
    numericInput("rat_level", "Interval level", 0.95, min = 0.50, max = 0.99, step = 0.01)
  ),
  conditionalPanel("input.rat_dataset === 'Your data'",
    radioButtons("rat_source", "CSV source", c("Paste CSV" = "paste", "Upload file" = "file"),
                 inline = TRUE),
    tags$p(class = "text-muted",
           "Wide counts use product,1,2,3,4,5. Long rows use product,rating plus optional count, weight, subject_id."),
    conditionalPanel("input.rat_source === 'paste'",
      textAreaInput("rat_paste", "Paste ratings CSV", dashboard_ratings_sample, rows = 6,
                    width = "100%"), textOutput("rat_sample_badge")),
    conditionalPanel("input.rat_source === 'file'",
      fileInput("rat_upload", "Upload ratings CSV", accept = ".csv")),
    conditionalPanel("output.rat_is_long",
      numericInput("rat_k", "Scale points (K)", 5, min = 2, max = 11, step = 1))
  ),
  conditionalPanel("input.rat_scale === 'standard'",
    selectInput("rat_reference", "Reference product", choices = c("Ref" = "item:0")),
    textOutput("rat_reference_note")),
  conditionalPanel("input.rat_scale !== 'standard'",
    uiOutput("rat_anchor_note")),
  conditionalPanel("output.rat_has_subjects",
    checkboxInput("rat_hierarchical", "Fit subject scale-usage variation")),
  conditionalPanel("output.rat_can_compare",
    checkboxInput("rat_compare_mle", "Compare with frequentist MLE", value = TRUE)),
  tags$details(class = "panel-sampling", tags$summary("Priors"), fields(
    numericInput("rat_prior_sd", "Location prior SD", 2.5, min = 0.01, step = 0.1),
    numericInput("rat_tau_sd", "Boundary prior SD", 2.0, min = 0.01, step = 0.1),
    conditionalPanel("output.rat_has_subjects && input.rat_hierarchical",
      numericInput("rat_sigma", "Subject SD prior scale", 0.5, min = 0.01, step = 0.1))
  )),
  uiOutput("rat_model_note"), uiOutput("rat_messages"),
  uiOutput("rat_mle_notice_top"),
  uiOutput("rat_backend_prompt"),
  tags$details(class = "panel-sampling", tags$summary("Sampling"), fields(
    numericInput("rat_chains", "Chains", 4, min = 1, max = 8),
    numericInput("rat_warmup", "Warmup draws", 1000, min = 0, max = 5000),
    numericInput("rat_draws", "Draws per chain", 1000, min = 2, max = 5000),
    numericInput("rat_seed", "Seed", 42, min = 0, max = 2147483647))),
  conditionalPanel("output.rat_can_sample",
    actionButton("rat_run", "Run ratings model", class = "btn-primary")),
  uiOutput("rat_preview_standalone"),
  conditionalPanel("output.rat_has_fit", takeaway("rat_takeaway")),
  uiOutput("rat_mle_notice"),
  conditionalPanel("output.rat_has_fit",
    uiOutput("rat_meta_caption"),
    uiOutput("rat_diagnostics"),
    uiOutput("rat_forest_heading"), uiOutput("rat_forest_ui"),
    conditionalPanel("output.rat_show_prob_best",
      uiOutput("rat_prob_best_heading"), uiOutput("rat_prob_best_ui")),
    conditionalPanel("output.rat_show_ideal",
      uiOutput("rat_ideal_heading"), uiOutput("rat_ideal_ui")),
    conditionalPanel("output.rat_show_superiority",
      tags$h4("Chance row product rates higher than column product"),
      uiOutput("rat_superiority_ui")),
    tags$h4("Product summary"), tags$div(class = "dashboard-table", tableOutput("rat_summary")),
    uiOutput("rat_pairs_heading"), uiOutput("rat_lrt_caption"),
    tags$div(class = "dashboard-table", tableOutput("rat_pairs")),
    tags$h4("Category boundaries (τ)"), tags$div(class = "dashboard-table", tableOutput("rat_boundaries")),
    uiOutput("rat_tau_subject")
  ),
  details(
    conditionalPanel("output.rat_has_fit",
      uiOutput("rat_ideal_table_heading"),
      tags$div(class = "dashboard-table", tableOutput("rat_ideal_table")),
      uiOutput("rat_subject_heading"),
      tags$div(class = "dashboard-table", tableOutput("rat_subjects")),
      uiOutput("rat_predicted_heading"),
      tags$div(class = "dashboard-table", tableOutput("rat_predicted")),
      tags$h4("Active data"),
      uiOutput("rat_used_data"),
      downloadButton("rat_products_csv", "Download product summary"),
      downloadButton("rat_pairs_csv", "Download pairwise contrasts"),
      downloadButton("rat_boundaries_csv", "Download category boundaries"),
      verbatimTextOutput("rat_code")
    )
  )
)

ranking_panel <- function() bslib::nav_panel("Ranking",
  fields(
    selectInput("rank_dataset", "Dataset", c(names(rank_presets), "Your data")),
    selectInput("rank_order", "Rank order",
                c("Lowest to highest" = "low_to_high", "Highest to lowest" = "high_to_low")),
    selectInput("rank_dependency", "Rank dependency",
                c("Equal" = "equal", "Free (learn thresholds)" = "free")),
    numericInput("rank_delta", "Smallest d′ that matters", .5, min = 0, step = .01)
  ),
  conditionalPanel("input.rank_dataset === 'Your data'",
    radioButtons("rank_source", "CSV source", c("Paste CSV" = "paste", "Upload file" = "file"),
                 inline = TRUE),
    conditionalPanel("input.rank_source === 'paste'",
      textAreaInput("rank_paste", "Paste ranking CSV", dashboard_ranking_sample, rows = 8,
                    width = "100%"), textOutput("rank_sample_badge")),
    conditionalPanel("input.rank_source === 'file'",
      fileInput("rank_upload", "Upload ranking CSV", accept = ".csv"))
  ),
  conditionalPanel("output.rank_has_subjects",
    checkboxInput("rank_hierarchical", "Fit subject-level variation")),
  conditionalPanel("output.rank_can_compare",
    checkboxInput("rank_compare_mle", "Compare with frequentist MLE", value = TRUE)),
  uiOutput("rank_model_note"), uiOutput("rank_messages"), uiOutput("rank_preview"),
  uiOutput("rank_mle_notice_top"),
  uiOutput("rank_backend_prompt"),
  conditionalPanel("output.rank_needs_sampling",
    tags$details(class = "panel-sampling", tags$summary("Sampling"), fields(
      numericInput("rank_chains", "Chains", 4, min = 1, max = 8),
      numericInput("rank_warmup", "Warmup draws", 1000, min = 0, max = 5000),
      numericInput("rank_draws", "Draws per chain", 1000, min = 2, max = 5000),
      numericInput("rank_seed", "Seed", 42, min = 0, max = 2147483647))),
    conditionalPanel("output.rank_can_sample",
      actionButton("rank_run", "Run ranking model", class = "btn-primary"))),
  conditionalPanel("output.rank_has_fit", takeaway("rank_takeaway")),
  uiOutput("rank_mle_notice"),
  conditionalPanel("output.rank_has_fit",
    uiOutput("rank_diagnostics"),
    tags$h4("Product locations"), uiOutput("rank_forest_ui"),
    conditionalPanel("output.rank_has_bayes",
      tags$h4("Rank probabilities"), uiOutput("rank_heatmap_ui")),
    tags$h4("Product summary"), tags$div(class = "dashboard-table", tableOutput("rank_summary")),
    uiOutput("rank_thresholds"), uiOutput("rank_tau")
  ),
  details(
    fields(
      selectInput("rank_reference", "Reference product", choices = c("A" = "item:0")),
      numericInput("rank_prior_sd", "Contrast prior SD", 2.5, min = 0, step = .1),
      numericInput("rank_level", "Interval level", .95, min = .50, max = .99, step = .01),
      conditionalPanel("input.rank_dependency === 'free'",
        numericInput("rank_concentration", "Threshold concentration", 2, min = 0, step = .1)),
      conditionalPanel("output.rank_has_subjects && input.rank_hierarchical",
        numericInput("rank_sigma", "Between-subject SD prior scale", .5, min = 0, step = .1))
    ),
    textOutput("rank_reference_note"),
    conditionalPanel("output.rank_has_fit",
      tags$h4("Pairwise contrasts"), uiOutput("rank_lrt_caption"),
      tags$div(class = "dashboard-table", tableOutput("rank_pairs")),
      uiOutput("rank_prediction_heading"), tags$div(class = "dashboard-table", tableOutput("rank_predictions")),
      uiOutput("rank_subject_heading"), tags$div(class = "dashboard-table", tableOutput("rank_subjects")),
      uiOutput("rank_large_heatmap"), tags$div(class = "dashboard-table", tableOutput("rank_matrix")),
      tags$h4("Active data"), tags$div(class = "dashboard-table", tableOutput("rank_used_data")),
      downloadButton("rank_products_csv", "Download product summary"),
      downloadButton("rank_pairs_csv", "Download pairwise contrasts"),
      verbatimTextOutput("rank_code")
    )
  )
)

ui <- bslib::page_navbar(
  title = tags$span(class = "sb-wordmark", "sensBayes"),
  window_title = "sensBayes",
  theme = bslib::bs_theme(
    version = 5, bg = "#F7F6F2", fg = "#1A2721", primary = "#A34A38", secondary = "#6B7B72",
    base_font = bslib::font_collection("Manrope", "Source Sans 3", "Segoe UI", "system-ui",
                                       "sans-serif"),
    "border-color" = "#D9D4C7", "input-bg" = "#EFECE4", "input-border-color" = "#D9D4C7",
    "border-radius" = "6px", "border-radius-sm" = "4px", "border-radius-lg" = "10px"),
  id = "dashboard_tab", fillable = FALSE,
  header = tags$head(tags$script(HTML("
    Shiny.addCustomMessageHandler('dashboard-preset', function(active) {
      document.querySelectorAll('.dashboard-presets button').forEach(function(button) {
        const selected = button.id === active;
        button.classList.toggle('dashboard-selected', selected);
        button.setAttribute('aria-pressed', String(selected));
      });
    });
    document.addEventListener('change', function(event) {
      if (event.isTrusted && event.target.id === 'rank_hierarchical') {
        Shiny.setInputValue('rank_hierarchy_choice', event.target.checked, {priority: 'event'});
      }
      if (event.isTrusted && event.target.id === 'rat_hierarchical') {
        Shiny.setInputValue('rat_hierarchy_choice', event.target.checked, {priority: 'event'});
      }
    });
    Shiny.addCustomMessageHandler('history-editor-valid', function(valid) {
      const editor = document.getElementById('history-editor');
      if (editor) editor.open = !valid;
    });
    document.addEventListener('shown.bs.tab', function() {
      document.querySelectorAll('.navbar-collapse.show').forEach(function(c) {
        if (window.bootstrap && window.bootstrap.Collapse) {
          window.bootstrap.Collapse.getOrCreateInstance(c, {toggle: false}).hide();
        }
      });
    });
  ")), tags$style(HTML("
    :root { --sb-page: #F7F6F2; --sb-sunk: #EFECE4; --sb-raised: #FCFBF8; --sb-ink: #1A2721;
      --sb-ink-2: #344840; --sb-muted: #566660; --sb-rule: #D9D4C7; --sb-rule-strong: #6B7B72;
      --sb-accent: #A34A38; --sb-accent-hover: #8B3F30; --sb-accent-pale: #F1DDD7; }
    html, body, .dashboard-table, pre, .selectize-dropdown-content {
      scrollbar-width: thin; scrollbar-color: #C9C3B4 transparent; }
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-thumb { background: #C9C3B4; border-radius: 4px; }
    ::-webkit-scrollbar-track { background: transparent; }
    body { background: var(--sb-page); color: var(--sb-ink); }
    .navbar { background: var(--sb-page) !important; border-bottom: 1px solid var(--sb-rule);
      box-shadow: none; }
    .navbar-brand { padding: .2rem 0; margin-right: 2rem; }
    .sb-wordmark { font: italic 400 1.6rem/1.1 \"Instrument Serif\", Georgia, \"Times New Roman\", serif;
      letter-spacing: -0.01em; color: var(--sb-ink); }
    .navbar .nav-link { color: var(--sb-ink-2); border-bottom: 2px solid transparent;
      transition: color 120ms, border-color 120ms; }
    .navbar .nav-link:hover { color: var(--sb-ink); }
    .navbar .nav-link.active, .navbar .nav-link.active:hover { color: var(--sb-accent);
      border-bottom-color: var(--sb-accent); }
    .tab-content { max-width: 1120px; margin: 0 auto; padding: 14px 12px 28px; }
    .tab-content h4 { font-size: 1.05rem; font-weight: 600; margin: 1.2rem 0 .45rem; }
    .text-muted, .text-secondary { color: var(--sb-muted) !important; }
    .control-label { color: var(--sb-ink-2); font-weight: 500; }
    table, .dashboard-metrics, .compare-hero, .dashboard-takeaway, input[type=number], pre,
    .shiny-text-output { font-variant-numeric: tabular-nums; }
    .form-control, .form-select, .selectize-input, .selectize-control.single .selectize-input.input-active {
      background: var(--sb-sunk) !important; border-color: var(--sb-rule); border-radius: 6px;
      box-shadow: none !important; }
    .selectize-control.single .selectize-input {
      display: flex; flex-wrap: nowrap; align-items: center; overflow: hidden;
      padding-right: 2rem; min-height: 37px; }
    .selectize-control.single .selectize-input > .item {
      flex: 0 1 auto; min-width: 0; white-space: nowrap; overflow: hidden;
      text-overflow: ellipsis; }
    .selectize-control.single .selectize-input > input { flex: 1 1 4px; min-width: 4px; }
    .selectize-dropdown { background: var(--sb-raised); border-color: var(--sb-rule); }
    .selectize-dropdown .active { background: var(--sb-accent-pale); color: var(--sb-ink); }
    .selectize-control.multi .selectize-input > div { background: var(--sb-raised);
      border: 1px solid var(--sb-rule); border-radius: 4px; color: var(--sb-ink); }
    .btn { border-radius: 6px; padding: .45rem 1.1rem; box-shadow: none;
      transition: transform 80ms cubic-bezier(0.16,1,0.3,1), background-color 120ms,
        border-color 120ms, color 120ms; }
    .btn:active { transform: scale(0.97); }
    .btn-default { background: var(--sb-raised); border: 1px solid var(--sb-rule); color: var(--sb-ink); }
    .btn-default:hover, .btn-default:focus-visible { background: var(--sb-sunk);
      border-color: var(--sb-rule-strong); color: var(--sb-ink); }
    .btn-primary { background: var(--sb-accent); border-color: var(--sb-accent); color: #FCFBF8; }
    .btn-primary:hover, .btn-primary:focus-visible { background: var(--sb-accent-hover);
      border-color: var(--sb-accent-hover); color: #FCFBF8; }
    .shiny-download-link { margin: 0 6px 8px 0; }
    .form-check-input:checked { background-color: var(--sb-accent); border-color: var(--sb-accent); }
    .table { --bs-table-bg: transparent; color: inherit; }
    .table > :not(caption) > * > * { border-bottom-color: var(--sb-rule); }
    .table th { font-weight: 600; color: var(--sb-ink-2); }
    pre { background: var(--sb-sunk); border: 1px solid var(--sb-rule); border-radius: 6px;
      padding: .7rem .85rem; font-size: .84rem; color: var(--sb-ink); }
    .alert { border-radius: 6px; }
    .dashboard-fields { display: grid; grid-template-columns: repeat(4,minmax(0,1fr));
      gap: 0 14px; align-items: end; }
    .dashboard-fields .form-group { margin-bottom: 10px; width: 100%; }
    .dashboard-fields:has(#rat_dataset), .dashboard-fields:has(#rank_dataset) {
      grid-template-columns: minmax(0,1.6fr) repeat(3,minmax(0,1fr)); }
    .dashboard-presets { display: flex; gap: 6px; flex-wrap: wrap; margin: 4px 0 14px; }
    .dashboard-presets .btn { font-size: .9rem; padding: .3rem .8rem; }
    .dashboard-presets .dashboard-selected, .dashboard-presets .dashboard-selected:hover {
      color: #FCFBF8; background: var(--sb-accent); border-color: var(--sb-accent); }
    .dashboard-takeaway { font-size: 1.42rem; font-weight: 600; margin: 8px 0 14px;
      max-width: 52rem; line-height: 1.32; letter-spacing: -0.01em; text-wrap: balance; }
    .compare-columns { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 28px; }
    .compare-columns section { border-top: 1px solid var(--sb-rule); padding-top: 10px; min-width: 0; }
    .compare-columns h2 { font-size: 1.05rem; font-weight: 600; margin: 0; color: var(--sb-ink-2); }
    .compare-hero { font-size: 1.8rem; font-weight: 600; line-height: 1.12; margin: 4px 0;
      letter-spacing: -0.02em; }
    .compare-columns section:last-child .compare-hero { color: var(--sb-accent); }
    .compare-caption { font-size: .88rem; line-height: 1.3; min-height: 2.3em; color: var(--sb-muted); }
    .dashboard-metrics { margin: 6px 0; }
    .dashboard-metrics div { display: flex; flex-wrap: wrap; gap: 3px 8px; }
    .dashboard-metrics dt { font-weight: 400; color: var(--sb-muted); }
    .dashboard-metrics dd { margin: 0; font-weight: 600; }
    .dashboard-details { border-top: 1px solid var(--sb-rule); margin-top: 14px; padding: 8px 0; }
    details > summary { cursor: pointer; font-weight: 600; color: var(--sb-ink-2); margin-bottom: 6px; }
    details > summary:hover { color: var(--sb-ink); }
    .dashboard-details > details { margin: 6px 0; }
    .tab-content pre { max-width: 100%; overflow-x: auto; }
    .panel-install { white-space: pre-wrap; overflow-wrap: anywhere; }
    .panel-sampling { padding-bottom: .85rem; }
    .dashboard-table { overflow-x: auto; }
    #rank_pairs td, #rat_pairs td { white-space: nowrap; }
    #rank_pairs th, #rat_pairs th { white-space: normal; vertical-align: bottom; }
    #rank_pairs td:first-child, #rat_pairs td:first-child { white-space: normal; min-width: 7rem; }
    #rank_pairs :is(th, td), #rat_pairs :is(th, td) { padding-inline: .4rem; }
    #rank_pairs :is(th, td):first-child, #rat_pairs :is(th, td):first-child {
      position: sticky; left: 0; z-index: 1; background: var(--sb-page);
    }
    :is(#rank_forest, #rank_heatmap, #rat_forest, #rat_prob_best, #rat_ideal, #rat_superiority) img {
      max-width: 100%; object-fit: contain;
    }
    .history-table table, .size-comparison-table table { width: 100%; }
    .history-table td, .history-table th, .size-comparison-table td,
    .size-comparison-table th { overflow-wrap: anywhere; }
    #history-editor { margin: 4px 0 10px; }
    :is(input, select, textarea, button, .nav-link, summary, .form-select, .form-check-input,
        .shiny-download-link, a.btn):focus-visible,
    .selectize-input:has(input:focus-visible) {
      outline: 2px solid #344840 !important; outline-offset: 2px; box-shadow: none !important;
    }
    @media (max-width: 700px) {
      .dashboard-fields, .dashboard-fields:has(#rat_dataset), .dashboard-fields:has(#rank_dataset) {
        grid-template-columns: repeat(2,minmax(0,1fr)); gap: 0 8px; }
      #rank_r_summary table { width: 100%; }
      #rank_r_summary :is(th, td) {
        font-size: .8rem; padding: .27rem .25rem; white-space: normal;
      }
      .compare-columns { gap: 10px; }
      .compare-columns .compare-hero { font-size: 1.55rem; }
      .compare-caption { min-height: 3.66em; }
      .dashboard-takeaway { font-size: 1.22rem; }
      .dashboard-fields .control-label { font-size: .9rem; }
      .history-table th, .history-table td, .size-comparison-table th,
      .size-comparison-table td {
        font-size: .85rem; padding: .38rem .3rem; overflow-wrap: normal;
      }
      .history-table th:first-child { min-width: 5.2rem; }
      .size-comparison-table th:first-child { min-width: 4.7rem; }
      #assurance_criterion + .selectize-control .selectize-input { font-size: .88rem; }
    }
    @media (max-width: 640px) {
      #rank_takeaway, #rat_takeaway { overflow-wrap: anywhere; }
      :is(#rank_pairs, #rat_pairs) :is(th, td) { font-size: .75rem; padding: .25rem .2rem; }
      :is(#rank_pairs, #rat_pairs) :is(th, td):first-child {
        box-sizing: border-box; min-width: 76px; max-width: 76px;
        white-space: normal; overflow-wrap: anywhere;
      }
    }
    @media (max-width: 520px) {
      :is(#rank_summary, #rank_tau_summary, #rat_summary, #rat_tau_subject_table) table { width: 100%; }
      :is(#rank_summary, #rank_tau_summary, #rat_summary, #rat_tau_subject_table) :is(th, td) {
        font-size: .8rem; padding: .27rem .25rem;
      }
      :is(#rank_summary, #rat_summary) th:first-child { overflow-wrap: normal; white-space: nowrap; }
      :is(#rank_summary, #rat_summary) td:first-child { overflow-wrap: anywhere; }
      :is(.history-table, .compare-priors-table) table { width: 100% !important; }
      :is(.history-table, .compare-priors-table) :is(th, td) {
        font-size: .78rem; padding: .28rem .19rem; overflow-wrap: normal;
      }
      :is(.history-table, .compare-priors-table) th:first-child { min-width: 0; }
    }
  "))),
  bslib::nav_panel("Compare",
    tags$div(class = "dashboard-presets",
             role = "group", `aria-label` = "Example results",
             lapply(seq_along(preset_ids), function(i) {
               actionButton(paste0("one_preset_", preset_ids[i]), preset_names[i],
                            class = if (i == 1L) "dashboard-selected",
                            `aria-pressed` = if (i == 1L) "true" else "false")
             })),
    fields(selectInput("one_method", "Protocol", dashboard_protocols),
           numericInput("one_n", "Trials", 30, min = 1, max = 10000),
           numericInput("one_k", "Correct", 12, min = 0, max = 30),
           delta_ui("one")),
    uiOutput("one_messages"), takeaway("one_takeaway"), uiOutput("one_summary"),
    plotOutput("one_plot", height = "275px"),
    details(prior_ui("one_prior", "d′ prior"), interval_ui("one"),
            checkboxInput("one_overlay", "Show prior curve", FALSE),
            plotOutput("one_psi", height = "240px"),
            downloadButton("one_summary_csv", "Download comparison"),
            verbatimTextOutput("one_code"))
  ),
  bslib::nav_panel("A-not-A and similar",
    fields(selectInput("two_method", "Protocol",
             c("A-not-A" = "anota", "Same-different" = "samediff", "2-AC" = "twoac")),
           delta_ui("two")),
    conditionalPanel("input.two_method === 'anota'", fields(
      numericInput("two_na", "A trials", 20, min = 1, max = 100000),
      numericInput("two_hits", "Hits", 16, min = 0, max = 20),
      numericInput("two_nb", "Not-A trials", 20, min = 1, max = 100000),
      numericInput("two_fa", "False alarms", 3, min = 0, max = 20))),
    conditionalPanel("input.two_method === 'samediff'", fields(
      numericInput("two_ss", "SS", 20, min = 0, max = 100000),
      numericInput("two_ds", "DS", 10, min = 0, max = 100000),
      numericInput("two_sd", "SD", 8, min = 0, max = 100000),
      numericInput("two_dd", "DD", 22, min = 0, max = 100000))),
    conditionalPanel("input.two_method === 'twoac'", fields(
      numericInput("two_a", "Prefer A", 10, min = 0, max = 100000),
      numericInput("two_middle", "No preference", 5, min = 0, max = 100000),
      numericInput("two_b", "Prefer B", 25, min = 0, max = 100000))),
    uiOutput("two_messages"), takeaway("two_takeaway"), uiOutput("two_summary"),
    plotOutput("two_plot", height = "300px"),
    details(prior_ui("two_d", "d′ prior"), prior_ui("two_t", "τ prior", "Normal", scale = 2),
            interval_ui("two"), plotOutput("two_contour"),
            downloadButton("two_summary_csv", "Download posterior summary"), verbatimTextOutput("two_code"))
  ),
  bslib::nav_panel("Priors and protocols",
    radioButtons("compare_mode", "Comparison",
                 c("Compare priors" = "Prior sensitivity", "Compare protocols" = "Protocol efficiency",
                   "Use past tests" = "Use past tests"),
                 inline = TRUE),
    conditionalPanel("input.compare_mode !== 'Use past tests'",
    fields(
      conditionalPanel("input.compare_mode === 'Prior sensitivity'",
                       selectInput("compare_method", "Protocol", dashboard_protocols)),
      conditionalPanel("input.compare_mode === 'Prior sensitivity'",
                       numericInput("compare_n", "Trials", 30, min = 1, max = 10000)),
      conditionalPanel("input.compare_mode === 'Prior sensitivity'",
                       numericInput("compare_k", "Correct", 12, min = 0, max = 30)),
      conditionalPanel("input.compare_mode === 'Protocol efficiency'",
        selectizeInput("compare_methods", "Protocols", dashboard_protocols,
                       selected = c("triangle", "tetrad", "twoafc"), multiple = TRUE)),
      conditionalPanel("input.compare_mode === 'Protocol efficiency'",
                       numericInput("compare_true_d", "Assumed true d′", 1.5, min = 0, max = 8)),
      conditionalPanel("input.compare_mode === 'Protocol efficiency'",
                       numericInput("compare_eff_n", "Trials", 30, min = 1, max = 10000)),
      delta_ui("compare")),
    conditionalPanel("input.compare_mode === 'Prior sensitivity'",
      selectizeInput("compare_presets", "Priors", names(dashboard_presets()),
                     selected = names(dashboard_presets())[1:3], multiple = TRUE, width = "100%")),
    uiOutput("compare_messages"), takeaway("compare_caption"),
    plotOutput("compare_plot", height = "300px"),
    tags$div(class = "dashboard-table compare-priors-table", tableOutput("compare_summary")),
    details(conditionalPanel("input.compare_mode === 'Protocol efficiency'",
                             prior_ui("compare_prior", "Analysis prior")),
            interval_ui("compare"), downloadButton("compare_csv", "Download comparison"),
            verbatimTextOutput("compare_code"))),
    conditionalPanel("input.compare_mode === 'Use past tests'",
      selectInput("hist_preset", "Past tests",
                  c(names(dashboard_history_presets), "Your data")),
      conditionalPanel("input.hist_preset === 'Your data'",
        tags$details(id = "history-editor", class = "dashboard-details",
          tags$summary(textOutput("hist_editor_label", inline = TRUE)),
          radioButtons("hist_csv_source", "CSV source", c("Paste CSV" = "paste", "Upload file" = "file"),
                       inline = TRUE),
          conditionalPanel("input.hist_csv_source === 'paste'",
            textAreaInput("hist_paste", "Paste past tests CSV", dashboard_history_sample, rows = 6,
                          width = "100%")),
          conditionalPanel("input.hist_csv_source === 'file'",
            fileInput("hist_upload", "Upload past tests CSV", accept = ".csv")),
          uiOutput("hist_csv_error"))),
      fields(selectInput("hist_method", "Protocol", dashboard_protocols, selected = "tetrad"),
             numericInput("hist_n", "Trials", 31, min = 1, max = 2147483647),
             numericInput("hist_k", "Correct", 16, min = 0, max = 31),
             delta_ui("hist", 1.5)),
      uiOutput("hist_messages"), takeaway("hist_takeaway"),
      uiOutput("hist_protocol_note"),
      uiOutput("hist_plot_frame"),
      tags$div(class = "dashboard-table history-table", tableOutput("hist_summary")),
      tags$p(class = "text-secondary", textOutput("hist_footnote", inline = TRUE)),
      details(
        fields(numericInput("hist_safeguard", "Safeguard weight", 0.2,
                            min = 0, max = 0.5, step = 0.05), interval_ui("hist"),
               checkboxInput("hist_overlay", "Show historical prior curve", FALSE)),
        uiOutput("hist_noise_controls"), textOutput("hist_sizing"), textOutput("hist_conflict_note"),
        textOutput("hist_diagnostics"), uiOutput("hist_fit_messages"),
        tableOutput("hist_preview"), downloadButton("hist_csv", "Download historical comparison"),
        verbatimTextOutput("hist_code")))
  ),
  bslib::nav_panel("Sample size",
    fields(selectInput("assurance_method", "Protocol", dashboard_protocols),
           selectInput("assurance_criterion", "Goal", c(
             "Confirm difference" = "difference", "Confirm similarity" = "similarity",
             "Narrow interval" = "hdi_width")),
           conditionalPanel("!input.assurance_design_enabled",
                            numericInput("assurance_point", "Expected d′", 1.5, min = 0, max = 8)),
           numericInput("assurance_max", "Maximum n", 120, min = 1, max = 500)),
    conditionalPanel("input.assurance_criterion !== 'hdi_width'", fields(
      delta_ui("assurance", 0.5),
      numericInput("assurance_threshold", "Required certainty", 0.95,
                   min = 0.01, max = 0.999))),
    conditionalPanel("input.assurance_criterion === 'hdi_width'", fields(
      numericInput("assurance_width", "Maximum interval width", 1.2, min = 0.001, max = 16),
      interval_ui("assurance"))),
    actionButton("assurance_run", "Calculate sample size", class = "btn-primary"),
    uiOutput("assurance_messages"), takeaway("assurance_status"),
    plotOutput("assurance_plot", height = "300px"),
    tags$div(class = "dashboard-table size-comparison-table", tableOutput("assurance_comparison")),
    tags$p(class = "text-secondary", textOutput("assurance_note", inline = TRUE)),
    details(checkboxInput("assurance_design_enabled", "Design prior", FALSE),
      conditionalPanel("input.assurance_design_enabled", prior_ui("assurance_design_prior", "Design prior", history = TRUE)),
      prior_ui("assurance_prior", "Analysis prior", history = TRUE),
      fields(numericInput("assurance_min", "Minimum n", 10, min = 1, max = 500),
             numericInput("assurance_target", "Target chance of success", 0.8,
                          min = 0.01, max = 0.999)),
      tags$div(class = "dashboard-table", tableOutput("assurance_summary")),
      downloadButton("assurance_csv", "Download sample sizes"), verbatimTextOutput("assurance_code"))
  ),
  bslib::nav_panel("Panel",
    fields(selectInput("tier2_dataset", "Dataset", c(
      "Moderate difference" = "moderate_difference", "Chance level" = "chance_level",
      "High heterogeneity" = "high_heterogeneity", "Your data" = "upload"))),
    conditionalPanel("input.tier2_dataset === 'upload'",
      radioButtons("tier2_csv_source", "CSV source", c("Paste CSV" = "paste", "Upload file" = "file"),
                   inline = TRUE),
      conditionalPanel("input.tier2_csv_source === 'file'",
        fileInput("tier2_upload", "Upload panel CSV", accept = ".csv")),
      conditionalPanel("input.tier2_csv_source === 'paste'",
        textAreaInput("tier2_paste", "Paste panel CSV", rows = 6, width = "100%",
                      placeholder = "correct,total,panelist_id\n7,12,P01\n5,12,P02"))),
    uiOutput("tier2_backend"),
    conditionalPanel("output.tier2_available",
      fields(selectInput("tier2_method", "Protocol", dashboard_protocols),
        conditionalPanel("output.tier2_has_groups",
          selectizeInput("tier2_groups", "Random effects", choices = NULL, multiple = TRUE)),
        selectInput("tier2_mu", "Population prior", c("Normal", "HalfNormal"))),
      tags$details(class = "panel-sampling", tags$summary("Sampling"), fields(
        numericInput("tier2_chains", "Chains", 4, min = 1, max = 8),
        numericInput("tier2_warmup", "Warmup draws", 1000, min = 0, max = 5000),
        numericInput("tier2_draws", "Draws per chain", 1000, min = 1, max = 5000),
        numericInput("tier2_seed", "Seed", 42, min = 0, max = 2147483647))),
      uiOutput("tier2_run_ui")),
    uiOutput("tier2_messages"), takeaway("tier2_takeaway"),
    tags$div(class = "dashboard-table", tableOutput("tier2_preview")),
    tableOutput("tier2_diagnostics"),
    conditionalPanel("output.tier2_fitted",
      plotOutput("tier2_posterior", height = "300px"), plotOutput("tier2_forest", height = "300px"),
      details(textOutput("tier2_caption"),
              tags$div(class = "dashboard-table", tableOutput("tier2_summary")),
              downloadButton("tier2_csv", "Download panel summary"), verbatimTextOutput("tier2_code")))
  ),
  ratings_panel(),
  ranking_panel()
)

dashboard_capture <- function(eval) {
  messages <- character()
  value <- withCallingHandlers(
    tryCatch(eval(), error = function(error) {
      messages <<- union(messages, conditionMessage(error))
      NULL
    }),
    warning = function(warning) {
      if (dashboard_protocol_warning(conditionMessage(warning))) invokeRestart("muffleWarning")
      message <- sub(
        "^delta=(\\S+) is at or below the lower bound (\\S+) for d_prime\\. .*$",
        paste0("Smallest d′ that matters (\\1) is at or below the model’s lower bound (\\2). ",
               "All posterior probability is above the threshold."),
        conditionMessage(warning), perl = TRUE)
      message <- gsub("d_prime", "d′", message, fixed = TRUE)
      messages <<- union(messages, message)
      invokeRestart("muffleWarning")
    }
  )
  list(value = value, messages = messages)
}

dashboard_messages <- function(result, extra = character()) {
  alert <- function(message, severity) {
    tags$div(class = paste0("alert alert-", severity), role = "status", message)
  }
  severity <- if (is.null(result$value)) "danger" else "warning"
  tagList(lapply(result$messages, alert, severity = severity),
          lapply(extra, alert, severity = "warning"))
}

dashboard_html_table <- function(data) {
  if (is.null(data) || !nrow(data)) return(NULL)
  cols <- names(data)
  header <- tags$thead(tags$tr(lapply(cols, tags$th)))
  body <- tags$tbody(lapply(seq_len(nrow(data)), function(i) {
    tags$tr(lapply(seq_along(data), function(j) tags$td(as.character(data[[j]][i]))))
  }))
  tags$div(class = "dashboard-table",
           tags$table(class = "table shiny-table table-spacing-s", header, body))
}

dashboard_display_table <- function(data) {
  format_number <- function(values, spec) {
    formatted <- sprintf(spec, values)
    ifelse(is.finite(values), sub("^-(0[.]?0*)$", "\\1", formatted), "—")
  }
  for (name in names(data)) {
    if (startsWith(name, "P(") || name %in% c("Assurance", "rhat")) {
      data[[name]] <- format_number(data[[name]], "%.4f")
    } else if (name %in% c("ess_bulk", "ess_tail")) {
      data[[name]] <- format_number(data[[name]], "%.0f")
    } else if (is.double(data[[name]])) {
      # renderTable uses two decimal places for the remaining numeric columns.
      values <- data[[name]]
      values[is.finite(values) & round(values, 2L) == 0] <- 0
      data[[name]] <- values
    }
  }
  data
}

dashboard_metrics <- function(values) {
  tags$dl(class = "dashboard-metrics", lapply(seq_along(values), function(i) {
    tags$div(tags$dt(names(values)[i]), tags$dd(values[[i]]))
  }))
}

dashboard_positive_delta <- function(delta) {
  if (!is.numeric(delta) || length(delta) != 1L || !is.finite(delta) || delta <= 0) {
    stop("Enter a positive, finite smallest d′ that matters.")
  }
  delta
}

server <- function(input, output, session) {
  prior_from_input <- function(id) dashboard_prior(
    req(input[[paste0(id, "_family")]]), loc = input[[paste0(id, "_loc")]],
    scale = input[[paste0(id, "_scale")]], lower = input[[paste0(id, "_lo")]],
    upper = input[[paste0(id, "_hi")]]
  )

  observeEvent(input$one_n, {
    if (isTRUE(is.finite(input$one_n))) updateNumericInput(session, "one_k", max = input$one_n)
  })
  observeEvent(input$compare_n, {
    if (isTRUE(is.finite(input$compare_n))) updateNumericInput(session, "compare_k", max = input$compare_n)
  })
  observeEvent(input$two_na, {
    if (isTRUE(is.finite(input$two_na))) updateNumericInput(session, "two_hits", max = input$two_na)
  })
  observeEvent(input$two_nb, {
    if (isTRUE(is.finite(input$two_nb))) updateNumericInput(session, "two_fa", max = input$two_nb)
  })
  observeEvent(input$two_method, {
    updateSelectInput(session, "two_t_family",
                      selected = if (input$two_method == "anota") "Normal" else "HalfNormal")
  }, ignoreInit = TRUE)

  download <- function(name, data) downloadHandler(
    filename = paste0(name, ".csv"),
    content = function(file) utils::write.csv(dashboard_sanitize_csv(data()), file,
                                              row.names = FALSE),
    contentType = "text/csv"
  )
  summary_one <- function(fit, rope, prob) {
    summary <- summary(fit, prob = prob)
    summary[["P(d′ > δ)"]] <- c(sensBayes::prob_different(fit, rope),
                                   rep(NA_real_, nrow(summary) - 1L))
    summary[["P(d′ < δ)"]] <- c(sensBayes::prob_similar(fit, rope),
                                   rep(NA_real_, nrow(summary) - 1L))
    summary
  }

  one_preset <- reactiveVal("small")
  preset_pending <- reactiveVal(NULL)
  preset_inputs <- reactive(c(
    input$one_method, input$one_k, input$one_n, input$one_rope, input$one_hdi,
    input$one_overlay, input$one_prior_family, input$one_prior_scale
  ))
  preset_values <- function(counts) c("triangle", counts, 1, 0.95, FALSE, "HalfNormal", 1.5)
  for (i in seq_along(preset_ids)) local({
    id <- preset_ids[i]
    counts <- dashboard_compare_presets()[[i]]
    observeEvent(input[[paste0("one_preset_", id)]], {
      preset_pending(preset_inputs())
      one_preset(id)
      updateSelectInput(session, "one_method", selected = "triangle")
      updateNumericInput(session, "one_n", value = counts[2L])
      updateNumericInput(session, "one_k", value = counts[1L], max = counts[2L])
      updateNumericInput(session, "one_rope", value = 1)
      updateNumericInput(session, "one_hdi", value = 0.95)
      updateCheckboxInput(session, "one_overlay", value = FALSE)
      updateSelectInput(session, "one_prior_family", selected = "HalfNormal")
      updateNumericInput(session, "one_prior_scale", value = 1.5)
    })
  })
  observeEvent(preset_inputs(), {
    id <- one_preset()
    if (!nzchar(id)) return()
    values <- preset_inputs()
    expected <- preset_values(dashboard_compare_presets()[[match(id, preset_ids)]])
    if (identical(values, expected)) preset_pending(NULL)
    else if (!identical(values, preset_pending())) {
      preset_pending(NULL)
      one_preset("")
    }
  })
  observe(session$sendCustomMessage("dashboard-preset", paste0("one_preset_", one_preset())))

  one <- reactive({
    req(input$one_method, !is.null(input$one_n), input$one_hdi, !is.null(input$one_k))
    dashboard_capture(function() {
      delta <- dashboard_positive_delta(input$one_rope)
      level <- input$one_hdi
      opts <- list(correct = input$one_k, total = input$one_n,
                   method = input$one_method, dprime_prior = prior_from_input("one_prior"),
                   hdi_prob = level)
      freq <- dashboard_frequentist_1d(opts$correct, opts$total, opts$method, delta, level)
      fit <- do.call(sensBayes::discrim_bayes, opts)
      list(fit = fit, options = opts, freq = freq,
           summary = dashboard_compare_tab_table(freq, fit, delta, level),
           other = dashboard_prior_sensitivity_range(opts$correct, opts$total, opts$method, delta))
    })
  })
  output$one_messages <- renderUI(dashboard_messages(one()))
  one_takeaway <- reactive({
    result <- req(one()$value)
    data <- result$summary
    dashboard_compare_takeaway(result$options$correct, result$options$total, result$freq,
                               data$chance_above[2L], data$upper[2L], input$one_hdi)
  })
  output$one_takeaway <- renderText(one_takeaway())
  output$one_summary <- renderUI({
    result <- req(one()$value)
    data <- result$summary
    label <- paste(dashboard_fmt_level(input$one_hdi), "interval")
    metrics <- function(row, label_last, tail) stats::setNames(
      c(dashboard_fmt_d(data$estimate[row]), dashboard_fmt_interval(data$lower[row], data$upper[row]),
        tail), c("d′", label, label_last))
    tags$div(class = "compare-columns",
      tags$section(tags$h2("Frequentist"),
        tags$div(class = "compare-hero", dashboard_fmt_p(result$freq$p_diff)),
        tags$div(class = "compare-caption",
                 "Chance of a result this strong if the products are the same"),
        dashboard_metrics(metrics(1L, "Similarity test", dashboard_fmt_p(result$freq$p_sim)))),
      tags$section(tags$h2("Bayesian"),
        tags$div(class = "compare-hero", dashboard_fmt_pct(data$chance_above[2L])),
        tags$div(class = "compare-caption", "Chance the difference is big enough to matter"),
        dashboard_metrics(c(metrics(2L, "Too small to matter", dashboard_fmt_pct(data$chance_below[2L])),
                            "Other priors" = result$other))))
  })
  output$one_plot <- renderPlot({
    result <- req(one()$value)
    prior <- if (isTRUE(input$one_overlay)) result$options$dprime_prior
    dashboard_plot_compare(result$freq, result$fit, input$one_rope, input$one_hdi, prior)
  }, alt = one_takeaway, execOnResize = TRUE, bg = "transparent")
  output$one_psi <- renderPlot({
    d <- seq(0, 8, length.out = 401)
    dashboard_plot_series(data.frame(x = d, y = sensBayes::psi(d, req(input$one_method)),
                                     series = "Psychometric curve"), "d′", "Probability correct")
  }, alt = "Probability of a correct response by d′.", execOnResize = TRUE, bg = "transparent")
  output$one_code <- renderText(dashboard_compare_tab_code(
    req(one()$value)$options, input$one_rope, input$one_hdi))
  output$one_summary_csv <- download("comparison", function() req(one()$value)$summary)

  two <- reactive({
    req(input$two_method, input$two_hdi)
    dashboard_capture(function() {
      dashboard_positive_delta(input$two_rope)
      method <- input$two_method
      counts <- switch(method,
        anota = list(hits = input$two_hits, n_a = input$two_na,
                     false_alarms = input$two_fa, n_not_a = input$two_nb),
        samediff = list(data = c(input$two_ss, input$two_ds, input$two_sd, input$two_dd)),
        twoac = list(data = c(input$two_a, input$two_middle, input$two_b))
      )
      d <- prior_from_input("two_d")
      tau <- prior_from_input("two_t")
      default_tau <- if (method == "anota") sensBayes::prior_normal(0, 2) else {
        sensBayes::prior_half_normal(2)
      }
      opts <- c(list(method = method, hdi_prob = input$two_hdi, dprime_prior = d,
                     tau_prior = if (!identical(tau, default_tau)) tau), counts)
      fit <- do.call(sensBayes::discrim_bayes, opts)
      list(fit = fit, options = opts, surface = dashboard_2d_joint_surface(fit, d, tau),
           summary = summary_one(fit, input$two_rope, input$two_hdi))
    })
  })
  output$two_messages <- renderUI(dashboard_messages(two()))
  two_takeaway <- reactive({
    data <- req(two()$value)$summary
    dashboard_two_takeaway(input$two_method, input$two_rope, data[["P(d′ > δ)"]][1L])
  })
  output$two_takeaway <- renderText(two_takeaway())
  output$two_summary <- renderUI({
    data <- req(two()$value)$summary
    below <- if (input$two_method == "samediff") "Too small to matter" else "Chance d′ < δ"
    dashboard_metrics(stats::setNames(
      c(dashboard_fmt_d(data$mean[1L]), dashboard_fmt_interval(data$hdi_low[1L], data$hdi_high[1L]),
        dashboard_fmt_pct(data[["P(d′ > δ)"]][1L]), dashboard_fmt_pct(data[["P(d′ < δ)"]][1L]),
        dashboard_fmt_d(data$mean[2L]), dashboard_fmt_d(data$sd[2L])),
      c("d′", paste(dashboard_fmt_level(input$two_hdi), "interval"), "Chance d′ > δ",
        below, "τ mean", "τ SD")))
  })
  output$two_plot <- renderPlot({
    dashboard_plot_posterior(req(two()$value)$fit, input$two_rope, input$two_hdi)
  }, alt = two_takeaway, execOnResize = TRUE, bg = "transparent")
  output$two_contour <- renderPlot(
    dashboard_plot_contour(req(two()$value)$surface),
    alt = function() paste("Joint posterior contour for d′ and τ.", two_takeaway()),
    execOnResize = TRUE, bg = "transparent")
  output$two_code <- renderText(dashboard_tier1_code(req(two()$value)$options, input$two_rope))
  output$two_summary_csv <- download("two-d-summary", function() req(two()$value)$summary)

  comparison <- reactive({
    req(input$compare_mode, input$compare_hdi)
    dashboard_capture(function() {
      dashboard_positive_delta(input$compare_rope)
      if (input$compare_mode == "Prior sensitivity") {
        presets <- dashboard_presets()[input$compare_presets]
        opts <- list(correct = input$compare_k, total = input$compare_n,
                     method = input$compare_method, hdi_prob = input$compare_hdi)
        fits <- lapply(presets, function(prior) {
          do.call(sensBayes::discrim_bayes, c(opts, list(dprime_prior = prior)))
        })
        opts$presets <- presets
      } else {
        opts <- list(methods = input$compare_methods, true_d = input$compare_true_d,
                     n = input$compare_eff_n, prior = prior_from_input("compare_prior"),
                     hdi_prob = input$compare_hdi)
        fits <- do.call(dashboard_efficiency, opts)
      }
      if (!length(fits)) stop("Select at least one model to compare.")
      list(fits = fits, options = opts,
           summary = dashboard_compare_table(fits, input$compare_rope, input$compare_hdi))
    })
  })
  output$compare_messages <- renderUI(dashboard_messages(comparison()))
  compare_takeaway <- reactive({
    data <- req(comparison()$value)$summary
    if (identical(input$compare_mode, "Protocol efficiency")) {
      method <- data$Model[which.min(data[["HDI Width"]])]
      dashboard_protocol_takeaway(method, input$compare_true_d)
    } else dashboard_prior_takeaway(data[["P(d′ > δ)"]])
  })
  output$compare_caption <- renderText(compare_takeaway())
  output$compare_summary <- renderTable({
    data <- req(comparison()$value)$summary
    models <- names(dashboard_protocols)[match(data$Model, dashboard_protocols)]
    models[is.na(models)] <- data$Model[is.na(models)]
    display <- data.frame(Model = models,
      "d′" = vapply(data$Mean, dashboard_fmt_d, character(1)),
      Interval = mapply(dashboard_fmt_interval, data[["HDI lower"]], data[["HDI upper"]]),
      "Chance d′ > δ" = vapply(data[["P(d′ > δ)"]], dashboard_fmt_pct, character(1)),
      check.names = FALSE)
    names(display)[3L] <- paste(dashboard_fmt_level(input$compare_hdi), "interval")
    display
  })
  output$compare_plot <- renderPlot({
    fits <- req(comparison()$value)$fits
    curves <- do.call(rbind, lapply(names(fits), function(name) {
      fit <- fits[[name]]
      label <- names(dashboard_protocols)[match(name, dashboard_protocols)]
      data.frame(x = fit$d_grid, y = fit$d_pdf, series = if (is.na(label)) name else label)
    }))
    upper <- max(vapply(fits, function(fit) fit$mean + 4 * fit$sd, numeric(1)))
    delta <- input$compare_rope
    dashboard_plot_series(curves, "d′", "Posterior density", upper = max(upper, 1.10 * delta))
  }, alt = compare_takeaway, execOnResize = TRUE, bg = "transparent")
  output$compare_code <- renderText({
    dashboard_compare_code(input$compare_mode, req(comparison()$value)$options, input$compare_rope)
  })
  output$compare_csv <- download("comparison", function() req(comparison()$value)$summary)

  history_paste_edited <- reactiveVal(FALSE)
  observeEvent(input$hist_paste, {
    if (!identical(input$hist_paste, dashboard_history_sample)) history_paste_edited(TRUE)
  }, ignoreInit = FALSE)
  history_sample_data <- reactive(
    !identical(input$hist_csv_source, "file") && !history_paste_edited()
  )
  history_library <- reactive(dashboard_capture(function() {
    raw <- input$hist_paste
    if (identical(input$hist_csv_source, "file")) {
      file <- input$hist_upload
      if (is.null(file)) stop("Choose a past tests CSV file.")
      if (file$size > 1000000L) stop("Past tests CSV must be no larger than 1 MB.")
      raw <- readBin(file$datapath, "raw", n = 1000001L)
    }
    if (is.null(raw)) raw <- dashboard_history_sample
    dashboard_parse_historical_csv(raw)
  }))
  output$hist_editor_label <- renderText({
    data <- history_library()$value
    if (is.null(data)) "Edit past tests" else sprintf("Edit past tests (%d)", nrow(data))
  })
  output$hist_csv_error <- renderUI(dashboard_messages(history_library()))
  observeEvent(history_library(), {
    session$sendCustomMessage("history-editor-valid", !is.null(history_library()$value))
  })
  history_choices <- reactive({
    user <- paste0("Your past tests", if (history_sample_data()) " (sample data)" else "")
    c(stats::setNames(paste0(names(dashboard_history_presets), " (synthetic)"),
                      paste0(names(dashboard_history_presets), " (synthetic)")),
      stats::setNames("Your past tests", user))
  })
  observeEvent(history_choices(), {
    for (id in c("assurance_prior_family", "assurance_design_prior_family")) {
      updateSelectInput(session, id, choices = c(dashboard_prior_families, history_choices()),
                        selected = isolate(input[[id]]))
    }
  })
  history_user_values <- reactiveVal(list(method = "tetrad", n = 31, k = 16, delta = 1.5))
  history_last_preset <- reactiveVal("Consistent category")
  observeEvent(input$hist_preset, {
    if (identical(history_last_preset(), "Your data")) {
      history_user_values(list(method = input$hist_method, n = input$hist_n,
                               k = input$hist_k, delta = input$hist_rope))
    }
    new <- if (input$hist_preset == "Your data") history_user_values() else
      list(method = "tetrad", n = 31, k = 16, delta = 1.5)
    updateSelectInput(session, "hist_method", selected = new$method)
    updateNumericInput(session, "hist_n", value = new$n)
    updateNumericInput(session, "hist_k", value = new$k, max = new$n)
    updateNumericInput(session, "hist_rope", value = new$delta)
    history_last_preset(input$hist_preset)
  }, ignoreInit = FALSE)
  observeEvent(input$hist_n, {
    if (isTRUE(is.finite(input$hist_n))) updateNumericInput(session, "hist_k", max = input$hist_n)
  })
  history_rows <- reactive({
    preset <- req(input$hist_preset)
    if (preset == "Your data") req(history_library()$value) else dashboard_history_presets[[preset]]
  })
  history_safeguard <- reactive({
    weight <- input$hist_safeguard
    if (is.null(weight)) 0.2 else {
      if (!is.finite(weight) || weight < 0 || weight > 0.5) stop("Choose a safeguard weight from 0 to 0.5.")
      weight
    }
  })
  history_archive <- reactive({
    preset <- req(input$hist_preset)
    if (preset != "Your data") return(list(preset))
    if (identical(input$hist_csv_source, "file")) {
      list(preset, "file", input$hist_upload$datapath)
    } else list(preset, "paste", input$hist_paste)
  })
  history_noise_generation <- reactiveVal(0L)
  observeEvent(history_archive(), {
    history_noise_generation(history_noise_generation() + 1L)
  }, priority = 100)
  history_noise_id <- function(method) paste("hist_noise", history_noise_generation(), method, sep = "_")
  history_noise_protocols <- reactive({
    sources <- sort(unique(history_rows()$protocol))
    method <- req(input$hist_method)
    if (identical(sources, method)) character() else sort(unique(c(sources, method)))
  })
  output$hist_noise_controls <- renderUI({
    protocols <- history_noise_protocols()
    if (!length(protocols)) return(NULL)
    tags$div(
      tags$p(class = "text-secondary", paste(
        "Higher values mean more perceptual noise from extra samples, fatigue,",
        "or memory load. Only ratios matter."
      )),
      do.call(fields, lapply(protocols, function(method) {
        id <- history_noise_id(method)
        numericInput(id, paste(names(dashboard_protocols)[match(method, dashboard_protocols)], "noise"),
                     isolate(input[[id]]) %||% 1, min = .25, max = 4, step = .05)
      })),
      uiOutput("hist_noise_error")
    )
  })
  history_noise_state <- reactive({
    protocols <- history_noise_protocols()
    if (!length(protocols)) return(list(valid = TRUE, values = numeric(), error = ""))
    values <- numeric(length(protocols))
    names(values) <- protocols
    for (i in seq_along(protocols)) {
      raw <- input[[history_noise_id(protocols[[i]])]]
      value <- if (is.null(raw)) 1 else raw
      if (!is.numeric(value) || length(value) != 1L || !is.finite(value) || value < .25 || value > 4) {
        return(list(valid = FALSE, values = numeric(), error = "Choose noise values from 0.25 to 4."))
      }
      values[[i]] <- as.numeric(value)
    }
    list(valid = TRUE, values = values, error = "")
  })
  output$hist_noise_error <- renderUI({
    err <- history_noise_state()$error
    if (nzchar(err)) tags$p(class = "text-danger small mb-0", err)
  })
  history_noise <- reactive({
    state <- history_noise_state()
    req(state$valid)
    dashboard_noise_items(state$values)
  })
  output$hist_protocol_note <- renderUI({
    note <- dashboard_history_notice(history_rows()$protocol, req(input$hist_method), history_noise())
    if (nzchar(note)) tags$p(class = "text-secondary", note)
  })
  history_fit_for <- dashboard_history_cache(function(key) {
    dashboard_capture(function() {
      if (is.null(key$noise)) sensBayes::prior_from_history(key$studies, robust_weight = 0) else
        sensBayes::prior_from_history(key$studies, robust_weight = 0,
                                    target_method = key$target, protocol_noise = key$noise)
    })
  })
  history_base <- reactive({
    noise <- history_noise()
    history_fit_for(list(
      studies = history_rows(),
      target = if (is.null(noise)) NULL else req(input$hist_method),
      noise = noise
    ))
  })
  history_fit <- reactive({
    fit <- history_base()
    if (!is.null(fit$value)) fit$value <- dashboard_history_safeguard(fit$value, history_safeguard())
    fit
  })
  history_bare <- reactive(history_base()$value)
  history_sizing <- reactive(dashboard_history_study_size(
    req(history_bare()), req(input$hist_method), dashboard_positive_delta(input$hist_rope)
  )) |> bindCache(history_rows(), input$hist_method, history_noise(), input$hist_rope, cache = "session")
  history_ess <- reactive(dashboard_without_protocol_warning(function() {
    active <- req(history_fit()$value)
    bare <- req(history_bare())
    method <- req(input$hist_method)
    list(active = sensBayes::prior_ess(active$prior, method),
         bare = if (active$robust_weight == 0) sensBayes::prior_ess(active$prior, method) else
           sensBayes::prior_ess(bare$map_prior, method))
  })) |> bindCache(history_rows(), history_safeguard(), input$hist_method, history_noise(), cache = "session")
  history_analysis <- reactive({
    history <- req(history_fit()$value)
    method <- req(input$hist_method)
    total <- req(input$hist_n)
    correct <- req(input$hist_k)
    dashboard_capture(function() {
      conflict <- sensBayes::prior_conflict(history, correct, total, method)
      priors <- stats::setNames(list(sensBayes::prior_half_normal(), history$prior, history$map_prior),
                               dashboard_history_models)
      if (history$robust_weight == 0) priors[[2L]] <- NULL
      fits <- lapply(priors, function(prior) {
        sensBayes::discrim_bayes(correct, total, method = method, dprime_prior = prior)
      })
      list(conflict = conflict, fits = fits, priors = priors)
    })
  })
  output$hist_messages <- renderUI({
    analysis <- history_analysis()
    if (is.null(analysis$value)) dashboard_messages(analysis)
  })
  output$hist_fit_messages <- renderUI({
    fit <- history_fit()
    analysis <- history_analysis()
    if (is.null(fit$value)) return(dashboard_messages(fit))
    tagList(lapply(union(fit$messages, analysis$messages), function(text) {
      tags$p(class = "text-secondary small", text)
    }))
  })
  history_takeaway <- reactive({
    value <- req(history_analysis()$value)
    dashboard_history_takeaway(value$fits, value$conflict,
                               dashboard_positive_delta(input$hist_rope), req(input$hist_hdi))
  })
  output$hist_takeaway <- renderText(history_takeaway())
  history_table <- reactive({
    value <- req(history_analysis()$value)
    dashboard_history_table(value$fits, value$conflict,
                            dashboard_positive_delta(input$hist_rope), req(input$hist_hdi))
  })
  output$hist_summary <- renderTable(history_table())
  output$hist_plot_frame <- renderUI({
    plotOutput("hist_plot", height = if (isTRUE(input$hist_overlay)) "430px" else "315px")
  })
  output$hist_plot <- renderPlot({
    value <- req(history_analysis()$value)
    delta <- dashboard_positive_delta(input$hist_rope)
    dashboard_plot_history(value$fits, delta, if (isTRUE(input$hist_overlay)) value$priors)
  }, alt = history_takeaway, execOnResize = TRUE, bg = "transparent")
  output$hist_footnote <- renderText({
    conflict <- req(history_analysis()$value)$conflict
    dashboard_history_footnote(nrow(history_rows()),
      input$hist_preset == "Your data" && history_sample_data(), input$hist_method, conflict$level,
      if (conflict$level != "strong") history_ess()$active)
  })
  output$hist_sizing <- renderText({
    conflict <- req(history_analysis()$value)$conflict
    if (conflict$level == "strong") {
      return("Because this result strongly conflicts with past tests, do not rely on this history alone to size a follow-up study.")
    }
    history_sizing()
  })
  output$hist_conflict_note <- renderText({
    conflict <- req(history_analysis()$value)$conflict
    if (conflict$level == "strong" && history_safeguard() > 0) {
      "When past tests and a new result disagree, the safeguard can widen the interval by allowing both explanations."
    }
  })
  output$hist_diagnostics <- renderText({
    conflict <- req(history_analysis()$value)$conflict
    fit <- req(history_fit()$value)
    ess <- history_ess()
    sprintf(paste(
      "MAP mean %.4f, SD %.4f. Hyperparameter means μ %.4f, σ %.4f.",
      "%d component(s), L1 error %.4f. ESS with safeguard %.2f, without %.2f.",
      "Conflict Bayes factor %.4g, predictive p %.4g."
    ), fit$map_summary$mean, fit$map_summary$sd, fit$hyper_summary$mu$mean,
    fit$hyper_summary$sigma$mean, max(1L, length(fit$map_prior$components)), fit$l1_error,
    ess$active, ess$bare, conflict$bf_conflict, conflict$p_predictive)
  })
  output$hist_preview <- renderTable({
    rows <- utils::head(history_rows(), 12L)
    data.frame(Correct = rows$correct, Trials = rows$total,
               Protocol = names(dashboard_protocols)[match(rows$protocol, dashboard_protocols)])
  }, digits = 0)
  output$hist_csv <- download("historical-comparison", history_table)
  output$hist_code <- renderText(dashboard_history_code(
    history_rows(), history_safeguard(), input$hist_k, input$hist_n,
    input$hist_method, input$hist_rope, input$hist_hdi, history_noise()
  ))
  planning_prior <- function(id, analysis) {
    label <- req(input[[paste0(id, "_family")]])
    preset <- sub(" \\(synthetic\\)$", "", label)
    studies <- if (preset %in% names(dashboard_history_presets)) dashboard_history_presets[[preset]] else
      if (label == "Your past tests") {
        value <- history_library()$value
        if (is.null(value)) stop("Fix the past tests CSV under Priors and protocols.")
        value
      } else return(prior_from_input(id))
    method <- req(input$assurance_method)
    matching <- identical(input$hist_preset, if (label == "Your past tests") "Your data" else preset)
    noise <- NULL
    if (matching) {
      state <- history_noise_state()
      if (!state$valid) stop(state$error)
      saved <- dashboard_noise_items(state$values)
      keys <- sort(unique(c(studies$protocol, method)))
      if (all(keys %in% names(saved))) noise <- dashboard_noise_items(saved[keys])
    }
    result <- history_fit_for(list(
      studies = studies,
      target = if (is.null(noise)) NULL else method,
      noise = noise
    ))
    if (is.null(result$value)) stop(paste(result$messages, collapse = " "))
    if (analysis) dashboard_history_safeguard(result$value, history_safeguard())$prior else
      result$value$map_prior
  }

  assurance_options <- reactive({
    design <- if (isTRUE(input$assurance_design_enabled)) {
      planning_prior("assurance_design_prior", analysis = FALSE)
    } else input$assurance_point
    narrow <- identical(input$assurance_criterion, "hdi_width")
    list(method = input$assurance_method, criterion = input$assurance_criterion,
         design_prior = design, analysis_prior = planning_prior("assurance_prior", analysis = TRUE),
         n_min = input$assurance_min, n_max = input$assurance_max,
         target_assurance = input$assurance_target,
         delta = if (narrow) 0.5 else input$assurance_rope,
         prob_threshold = if (narrow) 0.95 else input$assurance_threshold,
         max_hdi_width = if (narrow) input$assurance_width else 1.2,
         hdi_prob = if (narrow) input$assurance_hdi else 0.95)
  })
  assurance_defaults <- list(
    method = "triangle", criterion = "difference", design_prior = 1.5,
    analysis_prior = sensBayes::prior_half_normal(1.5), n_min = 10, n_max = 120,
    target_assurance = 0.8, delta = 0.5, prob_threshold = 0.95,
    max_hdi_width = 1.2, hdi_prob = 0.95)
  assurance_state <- reactiveVal(list(
    options = assurance_defaults, curve = do.call(dashboard_sample_size_comparison, assurance_defaults)))
  assurance_notice <- reactiveVal(list(messages = character()))
  observeEvent(input$assurance_run, {
    result <- dashboard_capture(function() {
      opts <- assurance_options()
      previous <- assurance_state()
      if (!is.null(previous) && isTRUE(all.equal(opts, previous$options, tolerance = 0))) return(previous)
      withProgress(message = "Evaluating sample sizes", value = 0, {
        curve <- do.call(dashboard_sample_size_comparison, c(opts, list(
          progress = function(value) setProgress(value = value))))
      })
      list(options = opts, curve = curve)
    })
    assurance_notice(result)
    if (!is.null(result$value)) assurance_state(result$value)
  })
  output$assurance_messages <- renderUI({
    snapshot <- assurance_state()
    current <- dashboard_capture(assurance_options)
    stale <- !is.null(snapshot) && !isTRUE(all.equal(snapshot$options, current$value, tolerance = 0))
    dashboard_messages(assurance_notice(),
      if (stale) "Inputs changed. The curve shows the last calculation.")
  })
  assurance_takeaway <- reactive({
    snapshot <- req(assurance_state())
    do.call(dashboard_comparison_takeaway, c(list(result = snapshot$curve), snapshot$options))
  })
  output$assurance_status <- renderText(assurance_takeaway())
  assurance_curves <- reactive({
    curve <- req(assurance_state())$curve
    columns <- c("n", "Bayesian", if (!is.null(curve$frequentist)) "Frequentist")
    curve$table[columns]
  })
  output$assurance_summary <- renderTable(dashboard_display_table(assurance_curves()))
  output$assurance_comparison <- renderTable({
    snapshot <- req(assurance_state())
    options <- snapshot$options
    dashboard_sample_size_table(snapshot$curve, options$n_min, options$n_max, options$target_assurance)
  })
  output$assurance_note <- renderText({
    snapshot <- req(assurance_state())
    opts <- snapshot$options
    notice <- dashboard_planning_notice(list(opts$design_prior, opts$analysis_prior), opts$method)
    if (is.null(snapshot$curve$frequentist)) {
      return(trimws(paste("This goal concerns interval width, so only Bayesian assurance is shown.", notice)))
    }
    note <- sprintf("Both approaches test against d′ = %s, not guessing.",
                    dashboard_fmt_d(snapshot$options$delta))
    if (!is.numeric(snapshot$options$design_prior)) {
      note <- paste0(note, " Frequentist evaluates at the fixed mean d′ = ",
                     dashboard_fmt_d(snapshot$curve$design_mean), ".")
    }
    trimws(paste(note, notice))
  })
  output$assurance_plot <- renderPlot({
    snapshot <- req(assurance_state())
    dashboard_plot_sample_size(snapshot$curve, snapshot$options$target_assurance)
  }, alt = assurance_takeaway, execOnResize = TRUE, bg = "transparent")
  output$assurance_code <- renderText(dashboard_sample_size_code(req(assurance_state())$options))
  output$assurance_csv <- download("sample-sizes", assurance_curves)

  datasets <- dashboard_datasets()
  tier2_raw <- reactive({
    dataset <- req(input$tier2_dataset)
    if (dataset %in% names(datasets)) return(dashboard_csv_text(datasets[[dataset]]$data))
    if (!identical(input$tier2_csv_source, "file")) return(input$tier2_paste)
    file <- input$tier2_upload
    if (is.null(file)) return(NULL)
    if (file$size > 1000000L) stop("CSV must be no larger than 1 MB.")
    con <- file(file$datapath, open = "rb")
    on.exit(close(con))
    rawToChar(readBin(con, "raw", n = 1000001L))
  })
  tier2_data <- reactive(dashboard_capture(function() {
    text <- tier2_raw()
    if (!length(text) || !nzchar(text)) return(NULL)
    dashboard_parse_hierarchical_csv(text)
  }))
  observeEvent(input$tier2_dataset, {
    method <- datasets[[input$tier2_dataset]]$method
    if (!is.null(method)) updateSelectInput(session, "tier2_method", selected = method)
  })
  tier2_group_choices <- reactive(intersect(dashboard_groups, names(tier2_data()$value)))
  output$tier2_has_groups <- function(...) length(tier2_group_choices()) > 0L
  outputOptions(output, "tier2_has_groups", suspendWhenHidden = FALSE)
  observeEvent(tier2_data(), {
    available <- tier2_group_choices()
    updateSelectizeInput(session, "tier2_groups", choices = available,
                         selected = intersect("session_id", available))
  })
  backend <- reactive(dashboard_cmdstan_status())
  output$tier2_available <- function(...) backend()$available
  outputOptions(output, "tier2_available", suspendWhenHidden = FALSE)
  output$tier2_backend <- renderUI({
    if (backend()$available) return(NULL)
    lines <- c(
      if (!requireNamespace("cmdstanr", quietly = TRUE))
        'install.packages("cmdstanr", repos = c("https://stan-dev.r-universe.dev", getOption("repos")))',
      'cmdstanr::install_cmdstan(cores = 2)')
    tagList(tags$p("Install CmdStan to fit this model."),
            tags$pre(class = "panel-install", paste(lines, collapse = "\n")))
  })
  output$tier2_run_ui <- renderUI({
    if (!backend()$available) return(NULL)
    actionButton("tier2_run", "Run panel model", class = "btn-primary",
                 disabled = is.null(tier2_data()$value))
  })
  tier2_options <- reactive({
    list(method = req(input$tier2_method), mu_prior = dashboard_prior(req(input$tier2_mu)),
         sigma_prior = sensBayes::prior_half_normal(0.5),
         chains = dashboard_sampling_value(input$tier2_chains, "Chains", 1L, 8L),
         iter_warmup = dashboard_sampling_value(input$tier2_warmup, "Warmup draws", 0L, 5000L),
         iter_sampling = dashboard_sampling_value(input$tier2_draws, "Draws", 1L, 5000L),
         seed = dashboard_sampling_value(input$tier2_seed, "Seed", 0L, .Machine$integer.max))
  })
  tier2_input <- reactive({
    list(dataset = input$tier2_dataset, csv_text = tier2_raw(),
         options = tier2_options(),
         groups = intersect(tier2_group_choices(), input$tier2_groups))
  })
  tier2_fit <- reactiveVal(NULL)
  output$tier2_fitted <- function(...) !is.null(tier2_fit())
  outputOptions(output, "tier2_fitted", suspendWhenHidden = FALSE)
  panel_takeaway <- reactive({
    fit <- req(tier2_fit())$fit
    if (isTRUE(is.finite(fit$mean))) dashboard_panel_takeaway(fit)
  })
  output$tier2_takeaway <- renderText(panel_takeaway())
  tier2_notice <- reactiveVal(list(messages = character()))
  observeEvent(input$tier2_run, {
    result <- dashboard_capture(function() {
      if (!backend()$available) stop(backend()$message)
      settings <- tier2_input()
      data <- dashboard_parse_hierarchical_csv(settings$csv_text, settings$groups)
      group_names <- intersect(c("panelist_id", settings$groups), names(data))
      args <- c(as.list(data[c("correct", "total", group_names)]), settings$options)
      withProgress(message = "Sampling the panel model", value = 0, {
        fit <- do.call(sensBayes::hierarchical_discrim, args)
        setProgress(value = 1)
      })
      list(settings = settings, fit = fit, timestamp = format(Sys.time(), tz = "UTC", usetz = TRUE),
           summary = dashboard_hierarchical_summary(fit))
    })
    tier2_notice(result)
    if (!is.null(result$value)) tier2_fit(result$value)
  })
  output$tier2_messages <- renderUI({
    snapshot <- tier2_fit()
    current <- dashboard_capture(tier2_input)
    stale <- !is.null(snapshot) && !identical(current$value, snapshot$settings)
    tagList(dashboard_messages(tier2_data()), dashboard_messages(tier2_notice(),
      if (stale) "Inputs changed. These results and downloads show the last fit."))
  })
  output$tier2_caption <- renderText({
    snapshot <- req(tier2_fit())
    opts <- snapshot$settings$options
    paste(snapshot$settings$dataset, opts$method, "Stan",
          paste("μ prior", dashboard_code_value(opts$mu_prior)),
          paste("σ prior", dashboard_code_value(opts$sigma_prior)), snapshot$timestamp, sep = " · ")
  })
  output$tier2_preview <- renderTable({
    if (is.null(tier2_fit())) dashboard_format_panel_preview(head(req(tier2_data()$value), 12))
  })
  output$tier2_diagnostics <- renderTable({
    diag <- req(tier2_fit())$fit$diagnostics
    x <- vapply(c("num_divergent", "max_rhat", "min_ess_bulk", "min_ess_tail"),
                function(key) if (is.null(diag[[key]])) NA_real_ else diag[[key]], numeric(1))
    shown <- ifelse(is.finite(x), sprintf(c("%.0f", "%.4f", "%.0f", "%.0f"), x), "—")
    data.frame(Diagnostic = c("Divergences", "Max R-hat", "Min bulk ESS", "Min tail ESS"), Value = shown)
  }, na = "—")
  output$tier2_posterior <- renderPlot({
    fit <- req(tier2_fit())$fit
    validate(need(dashboard_has_density(fit$draws$dprime_pop),
                  "Population density needs at least two finite, varying draws."))
    dashboard_plot_panel_posterior(fit)
  }, alt = panel_takeaway, execOnResize = TRUE, bg = "transparent")
  output$tier2_forest <- renderPlot(
    dashboard_plot_forest(req(tier2_fit())$summary),
    alt = function() paste("Panelist estimates and intervals.", panel_takeaway()),
    execOnResize = TRUE, bg = "transparent")
  output$tier2_summary <- renderTable(dashboard_display_table(req(tier2_fit())$summary), na = "—")
  output$tier2_code <- renderText({
    params <- req(tier2_fit())$settings
    dashboard_hierarchical_code(params$csv_text, params$groups, params$options)
  })
  output$tier2_csv <- download("hierarchical-summary", function() req(tier2_fit())$summary)
  rank_preset <- reactive(req(input$rank_dataset))
  rank_paste_edited <- reactiveVal(FALSE)
  observeEvent(input$rank_paste, {
    if (!identical(input$rank_paste, dashboard_ranking_sample)) rank_paste_edited(TRUE)
  })
  rank_sample_data <- reactive(
    identical(rank_preset(), "Your data") && identical(input$rank_source, "paste") && !rank_paste_edited()
  )
  output$rank_sample_badge <- renderText(if (rank_sample_data()) "Showing sample data. Paste your own CSV to replace it.")
  rank_data <- reactive(dashboard_capture(function() {
    preset <- rank_preset()
    if (preset != "Your data") return(rank_presets[[preset]])
    if (identical(input$rank_source, "file")) {
      upload <- input$rank_upload
      if (is.null(upload)) stop("Upload a CSV or switch to Paste.")
      if (isTRUE(upload$size > 1000000)) stop("Ranking CSV must be at most 1 MB.")
      return(dashboard_parse_ranking_csv(readBin(upload$datapath, "raw", n = 1000001L)))
    }
    dashboard_parse_ranking_csv(input$rank_paste %||% dashboard_ranking_sample)
  }))
  rank_user_settings <- reactiveVal(NULL)
  rank_user_reference <- reactiveVal(NULL)
  rank_user_hierarchy <- reactiveVal(NULL)
  rank_previous <- reactiveVal(NULL)
  rank_reference_state <- reactiveVal(list(preset = NULL, products = NULL, key = "item:0"))
  rank_hierarchy_override <- reactiveVal(NULL)
  rank_saved_fields <- c("rank_order", "rank_dependency", "rank_prior_sd",
                         "rank_delta", "rank_level", "rank_concentration", "rank_sigma")
  rank_selected_reference <- reactive({
    state <- rank_reference_state()
    key <- input$rank_reference
    if (is.null(key) || (isTRUE(state$pending) && identical(key, state$previous))) state$key else key
  })
  observeEvent(input$rank_reference, {
    state <- rank_reference_state()
    if (isTRUE(state$pending) && identical(input$rank_reference, state$key)) {
      state$pending <- FALSE
      rank_reference_state(state)
    }
  })
  observeEvent(rank_preset(), {
    preset <- rank_preset()
    if (identical(rank_previous(), "Your data")) {
      rank_user_settings(stats::setNames(lapply(rank_saved_fields, function(key) input[[key]]),
                                       rank_saved_fields))
      rank_user_reference(list(products = rank_reference_state()$products, key = rank_selected_reference()))
      rank_user_hierarchy(rank_hierarchy_override())
    }
    defaults <- list(rank_order = "low_to_high",
      rank_dependency = if (preset %in% names(dashboard_ranking_published)) "free" else "equal",
      rank_prior_sd = 2.5, rank_delta = .5, rank_level = .95,
      rank_concentration = 2, rank_sigma = .5)
    saved <- if (preset == "Your data") rank_user_settings() else NULL
    settings <- utils::modifyList(defaults, Filter(Negate(is.null), saved %||% list()))
    rank_previous(preset)
    rank_hierarchy_override(if (preset == "Your data") rank_user_hierarchy() else NULL)
    updateSelectInput(session, "rank_order", selected = settings$rank_order)
    updateSelectInput(session, "rank_dependency", selected = settings$rank_dependency)
    for (key in c("rank_prior_sd", "rank_delta", "rank_level", "rank_concentration", "rank_sigma")) {
      updateNumericInput(session, key, value = settings[[key]])
    }
  }, priority = 10)

  observeEvent(list(rank_preset(), rank_data()$value$products), {
    preset <- rank_preset()
    products <- rank_data()$value$products
    if (is.null(products)) return()
    old <- rank_reference_state()
    if (identical(old$preset, preset) && identical(old$products, products)) return()
    source <- if (identical(old$preset, preset)) {
      list(products = old$products, key = rank_selected_reference())
    } else if (preset == "Your data") rank_user_reference() else NULL
    key <- source$key %||% "item:0"
    if (!is.null(source$products) && startsWith(key, "item:")) {
      i <- as.integer(sub("item:", "", key, fixed = TRUE)) + 1L
      index <- match(source$products[i], products)
      key <- if (is.na(index)) "item:0" else paste0("item:", index - 1L)
    }
    choices <- dashboard_ranking_reference_choices(products)
    if (!key %in% names(choices)) key <- "item:0"
    previous <- input$rank_reference
    rank_reference_state(list(preset = preset, products = products, key = key,
                              previous = previous, pending = !identical(previous, key)))
    updateSelectInput(session, "rank_reference", choices = stats::setNames(names(choices), choices),
                      selected = key)
  })
  rank_hierarchical <- reactive({
    subjects <- rank_data()$value$subjects
    if (is.null(subjects)) return(FALSE)
    preset <- rank_preset()
    rank_hierarchy_override() %||% (preset == "Subject panel (hierarchical)" ||
      (preset == "Your data" && length(unique(subjects)) >= 2L))
  })
  observeEvent(input$rank_hierarchy_choice, {
    if (!is.null(rank_data()$value$subjects))
      rank_hierarchy_override(isTRUE(input$rank_hierarchy_choice))
  })
  observeEvent(rank_hierarchical(), {
    updateCheckboxInput(session, "rank_hierarchical", value = rank_hierarchical())
  })
  output$rank_has_subjects <- reactive(!is.null(rank_data()$value$subjects))
  outputOptions(output, "rank_has_subjects", suspendWhenHidden = FALSE)
  output$rank_reference_note <- renderText({
    if ("mean" %in% rank_data()$value$products)
      "Zero-sum centering is unavailable when a product is named mean."
  })

  rank_request <- reactive({
    request <- dashboard_capture(function() {
      data <- rank_data()$value
      if (is.null(data)) return(NULL)
      preset <- rank_preset()
      reference <- rank_selected_reference()
      if (!reference %in% names(dashboard_ranking_reference_choices(data$products))) reference <- "item:0"
      hierarchical <- rank_hierarchical()
      dependency <- input$rank_dependency %||%
        if (preset %in% names(dashboard_ranking_published)) "free" else "equal"
      options <- dashboard_ranking_options(
        order = input$rank_order %||% "low_to_high", dependency = dependency,
        reference_key = reference, prior_sd = input$rank_prior_sd %||% 2.5,
        delta = input$rank_delta %||% .5, level = input$rank_level %||% .95,
        hierarchical = hierarchical,
        concentration = if (dependency == "free") input$rank_concentration %||% 2 else 2,
        sigma = if (hierarchical) input$rank_sigma %||% .5 else .5
      )
      dashboard_ranking_mle_arguments(data, options)
      aggregate_tier <- dashboard_ranking_tier(data, options$dependency, FALSE)
      tier <- if (hierarchical) 2L else aggregate_tier
      list(preset = preset, data = data, options = options, tier = tier)
    })
    params <- request$value
    if (is.null(params)) return(request)
    validated <- dashboard_capture(function() {
      dashboard_ranking_arguments(params$data, params$options)
      dashboard_ranking_tier(params$data, params$options$dependency, params$options$hierarchical)
    })
    request$bayes_ok <- !is.null(validated$value)
    request$messages <- c(request$messages, validated$messages)
    request
  })
  rank_needs_sampling <- reactive(identical(rank_request()$value$tier, 2L))
  output$rank_needs_sampling <- rank_needs_sampling
  outputOptions(output, "rank_needs_sampling", suspendWhenHidden = FALSE)
  rank_can_sample <- reactive({
    rank_needs_sampling() && isTRUE(rank_request()$bayes_ok) &&
      !is.null(rank_sampling_validation()$value) &&
      dashboard_ranking_cmdstan_status()
  })
  output$rank_can_sample <- rank_can_sample
  outputOptions(output, "rank_can_sample", suspendWhenHidden = FALSE)
  output$rank_backend_prompt <- renderUI({
    if (!rank_needs_sampling() || !isTRUE(rank_request()$bayes_ok) ||
        is.null(rank_sampling_validation()$value) || rank_can_sample())
      return(NULL)
    tagList(tags$p("Install CmdStan to fit this ranking model."),
            tags$pre(class = "panel-install", paste(c(
              if (!requireNamespace("cmdstanr", quietly = TRUE))
                'install.packages("cmdstanr", repos = c("https://stan-dev.r-universe.dev", getOption("repos")))',
              "cmdstanr::install_cmdstan(cores = 2)"
            ), collapse = "\n")))
  })
  output$rank_preview <- renderUI({
    params <- rank_request()$value
    if (is.null(params) || params$tier != 2L) return(NULL)
    data <- params$data
    sizes <- paste(sort(unique(lengths(data$rankings))), collapse = ", ")
    caption <- paste(length(data$products), "active products ·",
                     format(sum(data$counts * data$weights), digits = 6), "effective trials · Block sizes", sizes)
    if (!is.null(data$subjects)) caption <- paste(caption, "·", length(unique(data$subjects)), "active subjects")
    tagList(tags$p(class = "text-muted", caption), tags$p(paste("Products:", paste(data$products, collapse = ", "))),
            tags$div(class = "dashboard-table", tableOutput("rank_preview_table")))
  })
  output$rank_preview_table <- renderTable(dashboard_ranking_preview(req(rank_request()$value)$data))

  rank_sampling <- reactive({
    read_control <- function(id, default, label, lower, upper) {
      value <- input[[id]]
      if (is.null(value) && !id %in% names(input)) value <- default
      dashboard_sampling_value(value, label, lower, upper)
    }
    list(backend = "cmdstan",
         chains = read_control("rank_chains", 4L, "Chains", 1L, 8L),
         iter_warmup = read_control("rank_warmup", 1000L, "Warmup draws", 0L, 5000L),
         iter_sampling = read_control("rank_draws", 1000L, "Draws per chain", 2L, 5000L),
         seed = read_control("rank_seed", 42L, "Seed", 0L, .Machine$integer.max))
  })
  rank_sampling_validation <- reactive(dashboard_capture(rank_sampling))
  rank_fit_cache <- dashboard_history_cache(function(key) {
    withProgress(message = "Computing ranking posterior", value = 0, {
      dashboard_capture(function() dashboard_fit_ranking(key$data, key$options,
                                                        list(backend = "quadrature")))
    })
  })
  rank_tier2_snapshot <- reactiveVal(NULL)
  rank_run_messages <- reactiveVal(list(value = NULL, messages = character()))
  observeEvent(input$rank_run, {
    params <- rank_request()$value
    if (is.null(params) || params$tier != 2L || !rank_can_sample()) return(invisible(NULL))
    settings <- rank_sampling_validation()$value
    result <- dashboard_capture(function() {
      withProgress(message = "Sampling the ranking model", value = 0, {
        fit <- dashboard_fit_ranking(params$data, params$options, settings)
        list(params = params, settings = settings, fit = fit)
      })
    })
    rank_run_messages(c(result, list(params = params, settings = settings)))
    if (!is.null(result$value)) {
      rank_tier2_snapshot(c(result$value, list(messages = result$messages)))
    }
  })
  rank_result <- reactive({
    if (!is.null(input$dashboard_tab) && !identical(input$dashboard_tab, "Ranking")) return(NULL)
    params <- rank_request()$value
    if (is.null(params)) return(NULL)
    if (params$tier == 1L) {
      if (!isTRUE(rank_request()$bayes_ok)) return(NULL)
      result <- rank_fit_cache(list(data = params$data, options = params$options))
      return(list(params = params, settings = list(backend = "quadrature"),
                  fit = result$value, messages = result$messages, stale = FALSE))
    }
    snapshot <- rank_tier2_snapshot()
    if (is.null(snapshot)) return(NULL)
    current <- rank_sampling_validation()$value
    failed <- rank_run_messages()
    run_failed <- identical(failed$params, params) && identical(failed$settings, current) &&
      is.null(failed$value) && length(failed$messages) > 0L
    snapshot$stale <- !identical(params, snapshot$params) || !identical(current, snapshot$settings) ||
      run_failed || !isTRUE(rank_request()$bayes_ok)
    snapshot
  })
  rank_display_params <- reactive(rank_result()$params %||% rank_request()$value)
  rank_can_compare <- reactive({
    params <- rank_display_params()
    !is.null(params) && !isTRUE(params$options$hierarchical)
  })
  output$rank_can_compare <- rank_can_compare
  outputOptions(output, "rank_can_compare", suspendWhenHidden = FALSE)
  rank_mle_cache <- dashboard_history_cache(function(key) {
    withProgress(message = "Computing frequentist MLE", value = 0, {
      dashboard_capture(function() dashboard_fit_ranking_mle(key$data, key$options))
    })
  })
  rank_mle_result <- reactive({
    if (!is.null(input$dashboard_tab) && !identical(input$dashboard_tab, "Ranking")) return(NULL)
    params <- rank_display_params()
    if (is.null(params) || isTRUE(params$options$hierarchical) ||
        !isTRUE(input$rank_compare_mle %||% TRUE)) return(NULL)
    if (identical(params$tier, 1L) && is.null(rank_result()$fit)) return(NULL)
    rank_mle_cache(dashboard_ranking_mle_key(params$data, params$options))
  })
  rank_mle <- reactive(rank_mle_result()$value)
  output$rank_has_fit <- reactive(!is.null(rank_result()$fit) || isTRUE(rank_mle()$converged))
  outputOptions(output, "rank_has_fit", suspendWhenHidden = FALSE)
  output$rank_has_bayes <- reactive(!is.null(rank_result()$fit))
  outputOptions(output, "rank_has_bayes", suspendWhenHidden = FALSE)
  output$rank_model_note <- renderUI({
    params <- rank_display_params()
    if (is.null(params)) return(NULL)
    note <- if (isTRUE(params$options$hierarchical)) {
      if (isTRUE(rank_request()$value$options$hierarchical)) dashboard_ranking_aggregate_note else
        paste("The last fit includes subject-level variation.", "Run an aggregate model to compare.")
    } else if (!is.null(params$data$subjects)) dashboard_ranking_pooling_note
    if (!is.null(note)) tags$p(class = "text-muted", note)
  })
  output$rank_messages <- renderUI({
    snapshot <- rank_result()
    request <- rank_request()
    params <- request$value
    validation <- if (rank_needs_sampling()) rank_sampling_validation() else list()
    run <- rank_run_messages()
    if (!identical(run$params, params) || !identical(run$settings, validation$value) ||
        !is.null(run$value)) run <- list()
    if (identical(request$bayes_ok, FALSE)) request$value <- NULL
    tagList(dashboard_messages(rank_data()), dashboard_messages(request),
            dashboard_messages(validation), dashboard_messages(run),
            dashboard_messages(list(value = snapshot$fit, messages = snapshot$messages %||% character()),
              if (isTRUE(snapshot$stale)) "Inputs changed. These results and downloads show the last fit."))
  })
  rank_mle_feedback <- reactive({
    mle <- rank_mle_result()
    status <- if (identical(mle$value$converged, FALSE)) mle$value$status_message
    dashboard_messages(mle, status)
  })
  output$rank_mle_notice_top <- renderUI({
    if (is.null(rank_result()$fit)) rank_mle_feedback()
  })
  output$rank_mle_notice <- renderUI({
    if (!is.null(rank_result()$fit)) rank_mle_feedback()
  })
  rank_takeaway <- reactive({
    snap <- rank_result()
    if (!is.null(snap$fit)) return(dashboard_ranking_takeaway(snap$fit, snap$params$data))
    mle <- rank_mle()
    req(isTRUE(mle$converged))
    dashboard_ranking_mle_takeaway(mle)
  })
  output$rank_takeaway <- renderText(rank_takeaway())
  output$rank_forest_ui <- renderUI({
    products <- req(rank_display_params())$data$products
    plotOutput("rank_forest", height = paste0(dashboard_ranking_forest_height(length(products)), "px"))
  })
  output$rank_heatmap_ui <- renderUI({
    m <- length(req(rank_result()$fit)$products)
    plotOutput("rank_heatmap", height = paste0(dashboard_ranking_heatmap_height(m), "px"))
  })
  output$rank_forest <- renderPlot({
    fit <- rank_result()$fit
    mle <- rank_mle()
    if (isTRUE(mle$converged)) {
      dashboard_plot_ranking_comparison(fit, mle, rank_display_params()$options$level)
    } else dashboard_plot_ranking_forest(req(fit))
  }, alt = rank_takeaway, execOnResize = TRUE, bg = "transparent")
  output$rank_heatmap <- renderPlot(dashboard_plot_ranking_heatmap(req(rank_result()$fit)),
                                    alt = rank_takeaway, execOnResize = TRUE, bg = "transparent")
  output$rank_summary <- renderTable({
    fit <- rank_result()$fit
    mle <- rank_mle()
    level <- req(rank_display_params())$options$level
    if (is.null(mle)) dashboard_ranking_summary_table(req(fit), level) else
      dashboard_ranking_mle_product_table(fit, mle, level)
  })
  output$rank_pairs <- renderTable({
    fit <- rank_result()$fit
    mle <- rank_mle()
    level <- req(rank_display_params())$options$level
    if (is.null(mle)) dashboard_ranking_pairwise_table(req(fit), level) else
      dashboard_ranking_mle_pairwise_table(fit, mle, level)
  })
  output$rank_lrt_caption <- renderUI({
    text <- dashboard_ranking_mle_caption(rank_mle())
    if (nzchar(text)) tags$p(class = "text-muted", text)
  })
  output$rank_diagnostics <- renderUI({
    snap <- rank_result()
    if (!identical(snap$params$tier, 2L) || is.null(snap$fit)) return(NULL)
    d <- snap$fit$diagnostics
    show <- function(number, digits) if (is.null(number) || !is.finite(number)) "—" else formatC(number, digits = digits, format = "f")
    fields(tags$div(tags$strong("Divergences"), tags$p(show(d$divergences %||% d$num_divergent, 0))),
           tags$div(tags$strong("Max R-hat"), tags$p(show(d$max_rhat, 4))),
           tags$div(tags$strong("Min bulk ESS"), tags$p(show(d$min_ess_bulk, 0))),
           tags$div(tags$strong("Min tail ESS"), tags$p(show(d$min_ess_tail, 0))))
  })
  output$rank_thresholds <- renderUI({
    fit <- rank_result()$fit
    mle <- rank_mle()
    options <- rank_display_params()$options
    if (!identical(options$dependency, "free") ||
        (is.null(fit$r_summary) && !isTRUE(mle$converged))) return(NULL)
    matrix <- fit$correlation_matrix %||% mle$correlation_matrix
    corr <- if (is.null(matrix)) numeric() else diag(matrix[-nrow(matrix), -1L, drop = FALSE])
    tagList(tags$h4("Rank thresholds (r)"), tags$div(class = "dashboard-table", tableOutput("rank_r_summary")),
            if (length(corr)) tags$p(paste("Adjacent rank correlations:", paste(vapply(corr, dashboard_fmt_d, character(1L)), collapse = ", "))),
            if (length(corr) == 3L)
              tags$p(sprintf("Lowest pair V₁₂ = %s. Highest pair V₃₄ = %s.",
                             dashboard_fmt_d(corr[1L]), dashboard_fmt_d(corr[3L]))))
  })
  output$rank_r_summary <- renderTable({
    fit <- rank_result()$fit
    mle <- rank_mle()
    req(fit$r_summary %||% mle$r_summary)
    dashboard_ranking_mle_threshold_table(fit, mle, rank_display_params()$options$level)
  })
  output$rank_tau <- renderUI({
    if (is.null(rank_result()$fit$tau_mu_summary)) return(NULL)
    tagList(tags$h4("Between-subject SD (τμ)"),
            tags$div(class = "dashboard-table", tableOutput("rank_tau_summary")))
  })
  output$rank_tau_summary <- renderTable({
    snap <- rank_result()
    dashboard_ranking_tau_table(req(snap$fit$tau_mu_summary), snap$params$options$level)
  })
  rank_prediction_fit <- reactive({
    fit <- rank_result()$fit
    mle <- rank_mle()
    req(!is.null(fit) || isTRUE(mle$converged))
    fit %||% mle
  })
  output$rank_prediction_heading <- renderUI({
    fit <- rank_prediction_fit()
    tagList(if (nrow(fit$predicted_probs)) tags$h4("Top predicted rankings"),
            if (any(lengths(rank_display_params()$data$rankings) > 8L))
              tags$p("Predicted rankings omit blocks with more than 8 items."))
  })
  output$rank_predictions <- renderTable(dashboard_ranking_prediction_table(rank_prediction_fit()))
  output$rank_subject_heading <- renderUI({
    if (!is.null(rank_result()$fit$subject_summary)) tags$h4("Subject estimates")
  })
  output$rank_subjects <- renderTable(dashboard_display_table(req(rank_result()$fit$subject_summary)))
  output$rank_large_heatmap <- renderUI({
    if (length(rank_result()$fit$products) > 12L) tags$h4("Rank probabilities")
  })
  output$rank_matrix <- renderTable({
    fit <- req(rank_result()$fit)
    if (length(fit$products) > 12L) {
      cbind(Product = fit$products, as.data.frame(fit$rank_probabilities, check.names = FALSE))
    }
  })
  output$rank_used_data <- renderTable(dashboard_ranking_preview(req(rank_display_params())$data))
  rank_export <- function(pairwise) {
    dashboard_ranking_mle_export(rank_result()$fit, rank_mle(),
                                 req(rank_display_params())$options$level, pairwise)
  }
  output$rank_products_csv <- download("ranking-products", function() req(rank_export(FALSE)))
  output$rank_pairs_csv <- download("ranking-pairwise", function() req(rank_export(TRUE)))
  output$rank_code <- renderText({
    snapshot <- rank_result()
    params <- req(rank_display_params())
    mle <- rank_mle()
    standalone <- is.null(snapshot$fit)
    req(!standalone || isTRUE(mle$converged))
    dashboard_ranking_code(params$data, params$options, snapshot$settings, params$preset,
                           comparison = !is.null(mle), mle_only = standalone)
  })

  rat_preset <- reactive(req(input$rat_dataset))
  rat_paste_edited <- reactiveVal(FALSE)
  observeEvent(input$rat_paste, {
    if (!identical(input$rat_paste, dashboard_ratings_sample)) rat_paste_edited(TRUE)
  })
  rat_sample_data <- reactive(
    identical(rat_preset(), "Your data") && identical(input$rat_source, "paste") && !rat_paste_edited()
  )
  output$rat_sample_badge <- renderText(if (rat_sample_data()) "Showing sample data. Paste your own CSV to replace it.")
  rat_raw_source <- reactive({
    if (!identical(rat_preset(), "Your data")) return(NULL)
    if (identical(input$rat_source, "file")) {
      upload <- input$rat_upload
      if (is.null(upload)) return(NULL)
      if (isTRUE(upload$size > dashboard_ratings_csv_max_bytes)) {
        return(structure(list(error = "Ratings CSV must be at most 500 KB."), class = "rat_upload_err"))
      }
      return(readBin(upload$datapath, "raw", n = dashboard_ratings_csv_max_bytes + 1L))
    }
    input$rat_paste %||% dashboard_ratings_sample
  })
  rat_is_long <- reactive({
    src <- rat_raw_source()
    !inherits(src, "rat_upload_err") && dashboard_is_long_ratings_csv(src)
  })
  output$rat_is_long <- function(...) rat_is_long()
  outputOptions(output, "rat_is_long", suspendWhenHidden = FALSE)

  rat_user_settings <- reactiveVal(NULL)
  rat_user_reference <- reactiveVal(NULL)
  rat_user_hierarchy <- reactiveVal(NULL)
  rat_previous <- reactiveVal(NULL)
  rat_reference_state <- reactiveVal(list(preset = NULL, products = NULL, key = "item:0"))
  rat_hierarchy_override <- reactiveVal(NULL)
  rat_saved_fields <- c("rat_scale", "rat_delta", "rat_level", "rat_k",
                        "rat_prior_sd", "rat_tau_sd", "rat_sigma")
  rat_selected_reference <- reactive({
    state <- rat_reference_state()
    key <- input$rat_reference
    if (is.null(key) || (isTRUE(state$pending) && identical(key, state$previous))) state$key else key
  })
  observeEvent(input$rat_reference, {
    state <- rat_reference_state()
    if (isTRUE(state$pending) && identical(input$rat_reference, state$key)) {
      state$pending <- FALSE
      rat_reference_state(state)
    }
  })
  observeEvent(rat_preset(), {
    preset <- rat_preset()
    if (identical(rat_previous(), "Your data")) {
      rat_user_settings(stats::setNames(lapply(rat_saved_fields, function(key) input[[key]]),
                                        rat_saved_fields))
      rat_user_reference(list(products = rat_reference_state()$products, key = rat_selected_reference()))
      rat_user_hierarchy(rat_hierarchy_override())
    }
    default_scale <- unname(dashboard_ratings_preset_scales[preset])
    if (is.na(default_scale)) default_scale <- "standard"
    defaults <- list(rat_scale = default_scale, rat_delta = 0.5, rat_level = 0.95,
                     rat_k = 5L, rat_prior_sd = 2.5, rat_tau_sd = 2.0, rat_sigma = 0.5)
    saved <- if (identical(preset, "Your data")) rat_user_settings() else NULL
    settings <- utils::modifyList(defaults, Filter(Negate(is.null), saved %||% list()))
    rat_previous(preset)
    rat_hierarchy_override(if (identical(preset, "Your data")) rat_user_hierarchy() else NULL)
    updateSelectInput(session, "rat_scale", selected = settings$rat_scale)
    for (key in c("rat_delta", "rat_level", "rat_k", "rat_prior_sd", "rat_tau_sd", "rat_sigma")) {
      updateNumericInput(session, key, value = settings[[key]])
    }
  }, priority = 10)

  rat_scale_active <- reactive({
    preset <- rat_preset()
    default_scale <- unname(dashboard_ratings_preset_scales[preset])
    if (is.na(default_scale)) default_scale <- "standard"
    input$rat_scale %||% default_scale
  })

  rat_data <- reactive(dashboard_capture(function() {
    preset <- rat_preset()
    scale_type <- rat_scale_active()
    if (!identical(preset, "Your data")) {
      d <- rat_presets[[preset]]
      dashboard_validate_ratings_scale(d, scale_type)
      return(d)
    }
    src <- rat_raw_source()
    if (inherits(src, "rat_upload_err")) stop(src$error, call. = FALSE)
    if (is.null(src)) stop("Upload a CSV or switch to Paste.", call. = FALSE)
    n_cat <- NULL
    if (dashboard_is_long_ratings_csv(src)) {
      raw_k <- input$rat_k
      if (is.null(raw_k) && !"rat_k" %in% names(input)) raw_k <- 5L
      if (is.null(raw_k) || is.na(raw_k)) {
        if (scale_type %in% c("jar", "relative")) {
          stop("Enter an odd whole number of scale points (3 to 11).", call. = FALSE)
        }
      } else {
        n_cat <- raw_k
      }
    }
    dashboard_parse_ratings_csv(src, scale_type = scale_type, n_categories = n_cat)
  }))

  observeEvent(list(rat_preset(), rat_data()$value$products), {
    preset <- rat_preset()
    products <- rat_data()$value$products
    if (is.null(products)) return()
    old <- rat_reference_state()
    if (identical(old$preset, preset) && identical(old$products, products)) return()
    source <- if (identical(old$preset, preset)) {
      list(products = old$products, key = rat_selected_reference())
    } else if (identical(preset, "Your data")) rat_user_reference() else NULL
    key <- source$key %||% "item:0"
    if (!is.null(source$products) && startsWith(key, "item:")) {
      i <- as.integer(sub("item:", "", key, fixed = TRUE)) + 1L
      index <- match(source$products[i], products)
      key <- if (is.na(index)) "item:0" else paste0("item:", index - 1L)
    }
    choices <- dashboard_ratings_reference_choices(products)
    if (!key %in% names(choices)) key <- "item:0"
    previous <- input$rat_reference
    rat_reference_state(list(preset = preset, products = products, key = key,
                             previous = previous, pending = !identical(previous, key)))
    updateSelectInput(session, "rat_reference", choices = stats::setNames(names(choices), choices),
                      selected = key)
  })

  rat_hierarchical <- reactive({
    subjects <- rat_data()$value$subjects
    if (length(subjects) < 2L) return(FALSE)
    preset <- rat_preset()
    rat_hierarchy_override() %||% (identical(preset, "Panelist scale usage (hierarchical)") ||
      (identical(preset, "Your data") && length(subjects) >= 2L))
  })
  observeEvent(input$rat_hierarchy_choice, {
    if (length(rat_data()$value$subjects) >= 2L) {
      rat_hierarchy_override(isTRUE(input$rat_hierarchy_choice))
    }
  })
  observeEvent(rat_hierarchical(), {
    updateCheckboxInput(session, "rat_hierarchical", value = rat_hierarchical())
  })
  output$rat_has_subjects <- function(...) length(rat_data()$value$subjects) >= 2L
  outputOptions(output, "rat_has_subjects", suspendWhenHidden = FALSE)
  output$rat_reference_note <- renderText({
    if ("mean" %in% rat_data()$value$products) {
      "Zero-sum centering is unavailable when a product is named mean."
    }
  })
  output$rat_anchor_note <- renderUI({
    scale <- rat_scale_active()
    if (!scale %in% c("jar", "relative")) return(NULL)
    anchor <- if (identical(scale, "jar")) "ideal" else "the reference"
    tags$p(class = "text-muted",
           sprintf("The middle category anchors %s at d′ = 0 with symmetric boundaries.", anchor))
  })

  rat_request <- reactive({
    request <- dashboard_capture(function() {
      data <- rat_data()$value
      if (is.null(data)) return(NULL)
      preset <- rat_preset()
      scale_type <- rat_scale_active()
      reference <- if (scale_type %in% c("jar", "relative")) "item:0" else rat_selected_reference()
      if (!scale_type %in% c("jar", "relative") &&
          !reference %in% names(dashboard_ratings_reference_choices(data$products))) {
        reference <- "item:0"
      }
      hierarchical <- rat_hierarchical()
      options <- dashboard_ratings_options(
        scale_type = scale_type,
        reference_key = reference,
        prior_sd = input$rat_prior_sd %||% 2.5,
        tau_sd = input$rat_tau_sd %||% 2.0,
        delta = input$rat_delta %||% 0.5,
        level = input$rat_level %||% 0.95,
        hierarchical = hierarchical,
        sigma = if (hierarchical) input$rat_sigma %||% 0.5 else 0.5
      )
      dashboard_ratings_mle_arguments(data, options)
      list(preset = preset, data = data, options = options)
    })
    params <- request$value
    if (is.null(params)) return(request)
    validated <- dashboard_capture(function() {
      dashboard_ratings_arguments(params$data, params$options)
    })
    request$bayes_ok <- !is.null(validated$value)
    request$messages <- c(request$messages, validated$messages)
    request
  })

  rat_sampling <- reactive({
    read_control <- function(id, default, label, lower, upper) {
      value <- input[[id]]
      if (is.null(value) && !id %in% names(input)) value <- default
      dashboard_sampling_value(value, label, lower, upper)
    }
    list(chains = read_control("rat_chains", 4L, "Chains", 1L, 8L),
         iter_warmup = read_control("rat_warmup", 1000L, "Warmup draws", 0L, 5000L),
         iter_sampling = read_control("rat_draws", 1000L, "Draws per chain", 2L, 5000L),
         seed = read_control("rat_seed", 42L, "Seed", 0L, .Machine$integer.max))
  })
  rat_sampling_validation <- reactive(dashboard_capture(rat_sampling))

  rat_can_sample <- reactive({
    isTRUE(rat_request()$bayes_ok) &&
      !is.null(rat_sampling_validation()$value) &&
      dashboard_ranking_cmdstan_status()
  })
  output$rat_can_sample <- function(...) rat_can_sample()
  outputOptions(output, "rat_can_sample", suspendWhenHidden = FALSE)
  output$rat_backend_prompt <- renderUI({
    if (!isTRUE(rat_request()$bayes_ok) || is.null(rat_sampling_validation()$value) || rat_can_sample()) {
      return(NULL)
    }
    tagList(tags$p("Install CmdStan to fit the Bayesian ratings model."),
            tags$pre(class = "panel-install", paste(c(
              if (!requireNamespace("cmdstanr", quietly = TRUE))
                'install.packages("cmdstanr", repos = c("https://stan-dev.r-universe.dev", getOption("repos")))',
              "cmdstanr::install_cmdstan(cores = 2)"
            ), collapse = "\n")))
  })

  rat_snapshot <- reactiveVal(NULL)
  rat_run_messages <- reactiveVal(list(value = NULL, messages = character()))
  observeEvent(input$rat_run, {
    params <- rat_request()$value
    if (is.null(params) || !rat_can_sample()) return(invisible(NULL))
    settings <- rat_sampling_validation()$value
    result <- dashboard_capture(function() {
      withProgress(message = "Sampling the ratings model", value = 0, {
        fit <- dashboard_fit_ratings(params$data, params$options, settings)
        list(params = params, settings = settings, fit = fit)
      })
    })
    rat_run_messages(c(result, list(params = params, settings = settings)))
    if (!is.null(result$value)) {
      rat_snapshot(c(result$value, list(messages = result$messages)))
    }
  })

  rat_result <- reactive({
    snapshot <- rat_snapshot()
    if (is.null(snapshot)) return(NULL)
    params <- rat_request()$value
    current <- rat_sampling_validation()$value
    failed <- rat_run_messages()
    run_failed <- identical(failed$params, params) && identical(failed$settings, current) &&
      is.null(failed$value) && length(failed$messages) > 0L
    snapshot$stale <- !identical(params, snapshot$params) || !identical(current, snapshot$settings) ||
      run_failed || !isTRUE(rat_request()$bayes_ok)
    snapshot
  })

  rat_display_params <- reactive(rat_result()$params %||% rat_request()$value)
  rat_can_compare <- reactive({
    params <- rat_display_params()
    !is.null(params) && !isTRUE(params$options$hierarchical)
  })
  output$rat_can_compare <- function(...) rat_can_compare()
  outputOptions(output, "rat_can_compare", suspendWhenHidden = FALSE)

  rat_mle_cache <- dashboard_history_cache(function(key) {
    withProgress(message = "Computing frequentist MLE", value = 0, {
      dashboard_capture(function() dashboard_fit_ratings_mle(key$data, key$options))
    })
  })
  rat_mle_result <- reactive({
    if (!is.null(input$dashboard_tab) && !identical(input$dashboard_tab, "Ratings")) return(NULL)
    params <- rat_display_params()
    if (is.null(params) || isTRUE(params$options$hierarchical) ||
        !isTRUE(input$rat_compare_mle %||% TRUE)) return(NULL)
    rat_mle_cache(dashboard_ratings_mle_key(params$data, params$options))
  })
  rat_mle <- reactive(rat_mle_result()$value)
  output$rat_has_fit <- function(...) !is.null(rat_result()$fit) || isTRUE(rat_mle()$converged)
  outputOptions(output, "rat_has_fit", suspendWhenHidden = FALSE)

  output$rat_show_prob_best <- function(...) {
    fit <- rat_result()$fit
    !is.null(fit) && length(fit$products) >= 2L
  }
  outputOptions(output, "rat_show_prob_best", suspendWhenHidden = FALSE)
  output$rat_show_ideal <- function(...) {
    fit <- rat_result()$fit
    mle <- rat_mle()
    main <- fit %||% if (isTRUE(mle$converged)) mle else NULL
    !is.null(main) && main$scale_type %in% c("jar", "relative") && !is.null(main$ideal_proportions)
  }
  outputOptions(output, "rat_show_ideal", suspendWhenHidden = FALSE)
  output$rat_show_superiority <- function(...) {
    fit <- rat_result()$fit
    !is.null(fit) && length(fit$products) >= 2L
  }
  outputOptions(output, "rat_show_superiority", suspendWhenHidden = FALSE)

  output$rat_model_note <- renderUI({
    params <- rat_display_params()
    if (is.null(params)) return(NULL)
    note <- if (isTRUE(params$options$hierarchical)) {
      if (isTRUE(rat_request()$value$options$hierarchical)) dashboard_ratings_aggregate_note else
        paste("The last fit includes subject scale-usage variation.", "Run an aggregate model to compare.")
    } else if (length(params$data$subjects) > 0L) dashboard_ratings_pooling_note
    if (!is.null(note)) tags$p(class = "text-muted", note)
  })

  output$rat_messages <- renderUI({
    snapshot <- rat_result()
    request <- rat_request()
    params <- request$value
    validation <- rat_sampling_validation()
    run <- rat_run_messages()
    if (!identical(run$params, params) || !identical(run$settings, validation$value) ||
        !is.null(run$value)) run <- list()
    if (identical(request$bayes_ok, FALSE)) request$value <- NULL
    tagList(dashboard_messages(rat_data()), dashboard_messages(request),
            dashboard_messages(validation), dashboard_messages(run),
            dashboard_messages(list(value = snapshot$fit, messages = snapshot$messages %||% character()),
              if (isTRUE(snapshot$stale)) "Inputs changed. These results and downloads show the last fit."))
  })

  rat_mle_feedback <- reactive({
    mle <- rat_mle_result()
    if (is.null(mle)) return(NULL)
    status <- if (identical(mle$value$converged, FALSE)) mle$value$status_message
    dashboard_messages(mle, status)
  })
  output$rat_mle_notice_top <- renderUI({
    if (is.null(rat_result()$fit)) rat_mle_feedback()
  })
  output$rat_mle_notice <- renderUI({
    if (!is.null(rat_result()$fit)) rat_mle_feedback()
  })

  output$rat_preview_standalone <- renderUI({
    if (!is.null(rat_result()$fit) || isTRUE(rat_mle()$converged)) return(NULL)
    data <- rat_request()$value$data
    if (is.null(data)) return(NULL)
    caption <- sprintf("%d products · %d categories · %s effective observations",
                       length(data$products), data$n_categories,
                       format(data$effective_trials, digits = 6))
    if (length(data$subjects) > 0L) {
      caption <- paste0(caption, sprintf(" · %d subjects", length(data$subjects)))
    }
    tagList(tags$p(class = "text-muted", caption),
            dashboard_html_table(dashboard_ratings_preview(data)))
  })

  rat_takeaway <- reactive({
    snap <- rat_result()
    if (!is.null(snap$fit)) return(dashboard_ratings_takeaway(snap$fit))
    mle <- rat_mle()
    req(isTRUE(mle$converged))
    dashboard_ratings_takeaway(mle)
  })
  output$rat_takeaway <- renderText(rat_takeaway())

  output$rat_meta_caption <- renderUI({
    fit <- rat_result()$fit
    mle <- rat_mle()
    main <- fit %||% if (isTRUE(mle$converged)) mle else NULL
    params <- rat_display_params()
    if (is.null(main) || is.null(params)) return(NULL)
    scale <- main$scale_type
    ref_heading <- if (scale %in% c("jar", "relative")) "Anchor" else "Reference"
    ref_text <- dashboard_format_ratings_reference(main$reference, scale, main$products)
    tags$p(class = "text-muted", sprintf(
      "%s · %d products · %d categories · %s: %s · %s interval",
      dashboard_ratings_scale_short_names[[scale]], length(main$products),
      length(main$categories), ref_heading, ref_text,
      dashboard_fmt_level(params$options$level)
    ))
  })

  output$rat_diagnostics <- renderUI({
    snap <- rat_result()
    if (is.null(snap$fit)) return(NULL)
    d <- snap$fit$diagnostics
    show <- function(number, digits) {
      if (is.null(number) || !is.finite(number)) "—" else formatC(number, digits = digits, format = "f")
    }
    fields(tags$div(tags$strong("Divergences"), tags$p(show(d$divergences %||% d$num_divergent, 0))),
           tags$div(tags$strong("Max R-hat"), tags$p(show(d$max_rhat, 4))),
           tags$div(tags$strong("Min bulk ESS"), tags$p(show(d$min_ess_bulk, 0))),
           tags$div(tags$strong("Min tail ESS"), tags$p(show(d$min_ess_tail, 0))))
  })

  output$rat_forest_heading <- renderUI({
    main <- rat_result()$fit %||% rat_mle()
    if (is.null(main)) return(NULL)
    title <- if (identical(main$scale_type, "jar")) {
      "Deviation from ideal (d′)"
    } else if (identical(main$scale_type, "relative")) {
      "Deviation from reference (d′)"
    } else {
      "Product locations (d′)"
    }
    tags$h4(title)
  })
  output$rat_forest_ui <- renderUI({
    products <- req(rat_display_params())$data$products
    plotOutput("rat_forest", height = paste0(dashboard_ratings_forest_height(length(products)), "px"))
  })
  output$rat_forest <- renderPlot({
    fit <- rat_result()$fit
    mle <- rat_mle()
    req(!is.null(fit) || isTRUE(mle$converged))
    opts <- req(rat_display_params())$options
    dashboard_plot_ratings_forest(fit, mle, opts$delta, opts$level)
  }, alt = rat_takeaway, execOnResize = TRUE, bg = "transparent")

  output$rat_prob_best_heading <- renderUI({
    fit <- rat_result()$fit
    if (is.null(fit) || length(fit$products) < 2L) return(NULL)
    tags$h4(if (identical(fit$scale_type, "jar")) {
      "Chance each product is closest to ideal"
    } else {
      "Chance each product rates highest"
    })
  })
  output$rat_prob_best_ui <- renderUI({
    fit <- req(rat_result()$fit)
    plotOutput("rat_prob_best", height = paste0(dashboard_ratings_bar_height(length(fit$products)), "px"))
  })
  output$rat_prob_best <- renderPlot(
    dashboard_plot_ratings_prob_best(req(rat_result()$fit)),
    alt = rat_takeaway, execOnResize = TRUE, bg = "transparent"
  )

  output$rat_ideal_heading <- renderUI({
    fit <- rat_result()$fit
    main <- fit %||% rat_mle()
    if (is.null(main) || !main$scale_type %in% c("jar", "relative")) return(NULL)
    is_hier <- !is.null(fit) && !is.null(fit$tau_subject_summary)
    tags$h4(if (identical(main$scale_type, "jar")) {
      if (is_hier) "Expected population-marginal category profile at ideal" else "Expected category profile at ideal"
    } else {
      if (is_hier) "Expected population-marginal category profile at reference" else "Expected category profile at reference"
    })
  })
  output$rat_ideal_ui <- renderUI({
    plotOutput("rat_ideal", height = "300px")
  })
  output$rat_ideal <- renderPlot({
    fit <- rat_result()$fit
    mle <- rat_mle()
    req(!is.null(fit) || isTRUE(mle$converged))
    dashboard_plot_ratings_ideal(fit, mle)
  }, alt = rat_takeaway, execOnResize = TRUE, bg = "transparent")

  output$rat_superiority_ui <- renderUI({
    fit <- req(rat_result()$fit)
    plotOutput("rat_superiority", height = paste0(dashboard_ratings_heatmap_height(length(fit$products)), "px"))
  })
  output$rat_superiority <- renderPlot(
    dashboard_plot_ratings_superiority(req(rat_result()$fit)),
    alt = rat_takeaway, execOnResize = TRUE, bg = "transparent"
  )

  output$rat_summary <- renderTable({
    fit <- rat_result()$fit
    mle <- rat_mle()
    req(!is.null(fit) || isTRUE(mle$converged))
    dashboard_ratings_product_table(fit, mle, req(rat_display_params())$options$level)
  })
  output$rat_pairs_heading <- renderUI({
    fit <- rat_result()$fit
    mle <- rat_mle()
    main <- fit %||% if (isTRUE(mle$converged)) mle else NULL
    if (is.null(main) || !nrow(main$pairwise_summary)) return(NULL)
    tags$h4("Pairwise contrasts")
  })
  output$rat_lrt_caption <- renderUI({
    text <- dashboard_ratings_mle_caption(rat_mle())
    if (nzchar(text)) tags$p(class = "text-muted", text)
  })
  output$rat_pairs <- renderTable({
    fit <- rat_result()$fit
    mle <- rat_mle()
    req(!is.null(fit) || isTRUE(mle$converged))
    dashboard_ratings_pairwise_table(fit, mle, req(rat_display_params())$options$level)
  })
  output$rat_boundaries <- renderTable({
    fit <- rat_result()$fit
    mle <- rat_mle()
    req(!is.null(fit) || isTRUE(mle$converged))
    dashboard_ratings_boundary_table(fit, mle, req(rat_display_params())$options$level)
  })
  output$rat_tau_subject <- renderUI({
    if (is.null(rat_result()$fit$tau_subject_summary)) return(NULL)
    tagList(tags$h4("Between-subject scale-usage SD"),
            tags$div(class = "dashboard-table", tableOutput("rat_tau_subject_table")))
  })
  output$rat_tau_subject_table <- renderTable({
    snap <- rat_result()
    dashboard_ranking_tau_table(req(snap$fit$tau_subject_summary), snap$params$options$level)
  })
  output$rat_ideal_table_heading <- renderUI({
    fit <- rat_result()$fit
    main <- fit %||% if (isTRUE(rat_mle()$converged)) rat_mle() else NULL
    if (is.null(main) || !main$scale_type %in% c("jar", "relative") || is.null(main$ideal_proportions)) {
      return(NULL)
    }
    is_hier <- !is.null(fit) && !is.null(fit$tau_subject_summary)
    tags$h4(if (identical(main$scale_type, "jar")) {
      if (is_hier) "Population-marginal ideal category proportions" else "Ideal category proportions"
    } else {
      if (is_hier) "Population-marginal reference category proportions" else "Reference category proportions"
    })
  })
  output$rat_ideal_table <- renderTable({
    fit <- rat_result()$fit
    mle <- rat_mle()
    req(!is.null(fit) || isTRUE(mle$converged))
    dashboard_ratings_ideal_table(fit, mle, req(rat_display_params())$options$level)
  })
  output$rat_subject_heading <- renderUI({
    if (!is.null(rat_result()$fit$subject_summary)) tags$h4("Subject scale-usage shifts")
  })
  output$rat_subjects <- renderTable({
    snap <- rat_result()
    dashboard_ratings_subject_table(req(snap$fit), snap$params$options$level)
  })
  output$rat_predicted_heading <- renderUI({
    fit <- rat_result()$fit
    tags$h4(if (!is.null(fit) && !is.null(fit$tau_subject_summary)) {
      "Observed vs. population-marginal predicted category probabilities"
    } else {
      "Observed vs. predicted category probabilities"
    })
  })
  output$rat_predicted <- renderTable({
    fit <- rat_result()$fit
    mle <- rat_mle()
    req(!is.null(fit) || isTRUE(mle$converged))
    dashboard_ratings_predicted_table(fit, mle)
  })
  output$rat_used_data <- renderUI({
    data <- req(rat_display_params())$data
    caption <- sprintf("%d products · %d categories · %s effective observations",
                       length(data$products), data$n_categories,
                       format(data$effective_trials, digits = 6))
    if (length(data$subjects) > 0L) {
      caption <- paste0(caption, sprintf(" · %d subjects", length(data$subjects)))
    }
    tagList(tags$p(class = "text-muted", caption),
            dashboard_html_table(dashboard_ratings_preview(data)))
  })
  output$rat_products_csv <- download("ratings-products", function() {
    fit <- rat_result()$fit
    mle <- rat_mle()
    req(!is.null(fit) || isTRUE(mle$converged))
    dashboard_ratings_product_export(fit, mle, req(rat_display_params())$options$level)
  })
  output$rat_pairs_csv <- download("ratings-pairwise", function() {
    fit <- rat_result()$fit
    mle <- rat_mle()
    req(!is.null(fit) || isTRUE(mle$converged))
    dashboard_ratings_pairwise_export(fit, mle, req(rat_display_params())$options$level)
  })
  output$rat_boundaries_csv <- download("ratings-boundaries", function() {
    fit <- rat_result()$fit
    mle <- rat_mle()
    req(!is.null(fit) || isTRUE(mle$converged))
    dashboard_ratings_boundary_export(fit, mle, req(rat_display_params())$options$level)
  })
  output$rat_code <- renderText({
    snapshot <- rat_result()
    params <- req(rat_display_params())
    mle <- rat_mle()
    standalone <- is.null(snapshot$fit)
    req(!standalone || isTRUE(mle$converged))
    dashboard_ratings_code(params$data, params$options, snapshot$settings %||% list(),
                           comparison = !is.null(mle), mle_only = standalone)
  })

}

shinyApp(ui, server)
