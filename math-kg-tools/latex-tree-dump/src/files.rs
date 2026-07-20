// Code for handling .tex file contents

use crate::semantic::SemNode;

pub fn walk_file_for_includes(n: &SemNode) -> Vec<String> {
    let mut includes = Vec::new();

    fn walker(node: &SemNode, accum: &mut Vec<String>) {
        if node.kind == "raw:latex_include" && !node.children.is_empty() {
            if let Some(pathname) = &node.children[0].lookup_attribute("text") {
                accum.push(pathname.clone());
            }
        } else {
            for child in &node.children {
                walker(child, accum);
            }
        }
    }

    walker(n, &mut includes);

    includes
}

pub fn find_file_in_document<'a>(n: &'a SemNode, target_fname: &str) -> Option<&'a SemNode> {
    assert!(n.kind == "document");

    // find the child of the document that is the root file that we want to scan for
    // includes
    for child in &n.children {
        if child.kind == "file" {
            if let Some(fname) = child.lookup_attribute("filename") {
                if fname == target_fname {
                    return Some(child);
                }
            }
        } else {
            println!("Not a file");
        }
    }

    None
}

pub fn find_file_in_document_mut<'a>(
    n: &'a mut SemNode,
    target_fname: &str,
) -> Option<&'a mut SemNode> {
    assert!(n.kind == "document");

    for child in &mut n.children {
        if child.kind == "file" {
            if let Some(fname) = child.lookup_attribute("filename") {
                if fname == target_fname {
                    return Some(child);
                }
            }
        } else {
            println!("Not a file");
        }
    }

    None
}
