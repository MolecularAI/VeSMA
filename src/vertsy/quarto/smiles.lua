-- Render fenced ```smiles / ```rxn / ```reaction-smiles code blocks to publication-style
-- monochrome, uniform-bond-scale vector SVGs via RDKit.
--
-- Single-pass Pandoc filter: collects every SMILES block in the document, invokes
-- `python -m vertsy.smiles_svg` once in batch, and inserts each SVG drawing directly above its
-- copyable SMILES block. Optional YAML metadata `smiles-bond-pt` overrides the C-C bond length
-- in typographic points. When rendering to Typst, also adds non-destructive inline-SMILES
-- wrapping and clean page breaks between targets and routes so the source Markdown stays pure.

local SMILES_CLASSES = {
  smiles = true,
  rxn = true,
  ["reaction-smiles"] = true,
}

local function is_smiles_block(el)
  for _, cls in ipairs(el.classes) do
    if SMILES_CLASSES[cls] then
      return true
    end
  end
  return false
end

local function trim(text)
  return (text:gsub("^%s+", ""):gsub("%s+$", ""))
end

local function is_typst_format()
  if quarto and quarto.doc and quarto.doc.is_format then
    return quarto.doc.is_format("typst")
  end
  return FORMAT:match("typst") ~= nil
end

local TYPST_PREAMBLE = [[
// Allow long SMILES to wrap without adding characters to the copied text.
#show raw.where(block: false): it => {
  set text(font: "DejaVu Sans Mono", size: 0.82em, hyphenate: false)
  it.text.clusters().map(c => text(c)).intersperse(h(0.1pt)).join()
}

// Keep SMILES SVGs at their exact physical bond scale when they fit the column;
// scale down proportionally only when wider than the available page width.
#show image: it => layout(avail => {
  let sz = measure(it)
  if sz.width > avail.width {
    let factor = (avail.width / sz.width) * 100%
    scale(factor, reflow: true, it)
  } else {
    it
  }
})
]]

function Pandoc(doc)
  local items = {}
  doc:walk({
    CodeBlock = function(el)
      if is_smiles_block(el) then
        local text = trim(el.text)
        if text ~= "" then
          table.insert(items, text)
        end
      end
    end,
  })

  local paths = {}
  if #items > 0 then
    local python = os.getenv("QUARTO_PYTHON") or "python3"
    local rel_dir = ".smiles-rendered"
    local abs_dir = pandoc.system.get_working_directory() .. "/" .. rel_dir
    local bond_pt = nil
    if doc.meta["smiles-bond-pt"] then
      local raw_bond = trim(pandoc.utils.stringify(doc.meta["smiles-bond-pt"])):gsub("pt$", "")
      bond_pt = tonumber(raw_bond)
      if not bond_pt or bond_pt <= 0 then
        error("smiles-bond-pt must be a positive number (optionally ending in 'pt'), got: " .. raw_bond)
      end
    end
    local payload = pandoc.json.encode({
      out_dir = abs_dir,
      rel_dir = rel_dir,
      items = items,
      bond_pt = bond_pt,
    })
    local output = pandoc.pipe(python, { "-m", "vertsy.smiles_svg" }, payload)
    paths = pandoc.json.decode(output)
  end

  doc = doc:walk({
    CodeBlock = function(el)
      if is_smiles_block(el) then
        local text = trim(el.text)
        local path = paths[text]
        if path then
          return {
            pandoc.Para({ pandoc.Image({ pandoc.Str(text) }, path) }),
            el,
          }
        end
      end
    end,
  })

  if is_typst_format() then
    local blocks = { pandoc.RawBlock("typst", TYPST_PREAMBLE) }
    local seen_target = false
    for _, block in ipairs(doc.blocks) do
      if block.t == "Header" then
        local heading = pandoc.utils.stringify(block)
        if block.level == 1 and heading:match("^Target%s+%d+") then
          if seen_target then
            table.insert(blocks, pandoc.RawBlock("typst", "#pagebreak()"))
          end
          seen_target = true
        elseif (block.level == 1 or block.level == 2) and heading:match("^Route%s+%d+") then
          table.insert(blocks, pandoc.RawBlock("typst", "#pagebreak()"))
        end
      end
      table.insert(blocks, block)
    end
    doc.blocks = blocks
  end

  return doc
end
